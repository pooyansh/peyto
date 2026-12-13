-- Key revocation with an audit trail, and bootstrap keys that retire the key they replace.
--   core.api_key_events          one row per revoke, scheduled revoke or bootstrap supersede. Rows
--                                are never deleted and no key material is stored (sha256 only).
--   core.api_keys.bootstrap      true for keys stored by core.register_api_key (the bootstrap
--                                one-shots); only those are retired by a later bootstrap.
--   core.revoke_api_key_at       revoke by sha256 hex prefix, now (revoked_at) or at a future time
--                                (expires_at, which auth already checks); refuses the last active
--                                admin key unless forced.
--   core.register_api_key        gains p_grace: when a NEW bootstrap key is stored, the other
--                                active bootstrap keys of the same principal end after p_grace
--                                (never later than they already did). NULL keeps the old behaviour.
-- A timed end uses expires_at, so the API, serve and the console need no change: they all check
-- revoked_at IS NULL and expires_at.
ALTER TABLE core.api_keys ADD COLUMN IF NOT EXISTS bootstrap boolean NOT NULL DEFAULT false;

CREATE TABLE IF NOT EXISTS core.api_key_events (
  id         bigserial PRIMARY KEY,
  at         timestamptz NOT NULL DEFAULT now(),
  action     text NOT NULL CHECK (action IN ('revoke', 'schedule_revoke', 'bootstrap_supersede')),
  key_sha256 bytea NOT NULL,
  principal  text NOT NULL,
  actor      text NOT NULL,
  detail     jsonb NOT NULL DEFAULT '{}'::jsonb
);
ALTER TABLE core.api_key_events OWNER TO queue_owner;
ALTER SEQUENCE core.api_key_events_id_seq OWNER TO queue_owner;
REVOKE ALL ON core.api_key_events FROM PUBLIC;
GRANT SELECT ON core.api_key_events TO api_role;

-- The HTTP path (DELETE /v1/keys/{id}) keeps its behaviour and now writes an audit row.
CREATE OR REPLACE FUNCTION core.revoke_api_key(p_key_sha256 bytea) RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE who text;
BEGIN
  UPDATE core.api_keys SET revoked_at = now()
   WHERE key_sha256 = p_key_sha256 AND revoked_at IS NULL
  RETURNING principal INTO who;
  IF FOUND THEN
    INSERT INTO core.api_key_events (action, key_sha256, principal, actor)
    VALUES ('revoke', p_key_sha256, who, 'api');
  END IF;
  RETURN FOUND;
END $$;

-- Returns the moment the key stops working. Errors: no_data_found (no key with that prefix),
-- too_many_rows (prefix not unique), object_not_in_prerequisite_state (already ended),
-- restrict_violation (last active admin key and not forced), invalid_parameter_value (bad prefix).
CREATE OR REPLACE FUNCTION core.revoke_api_key_at(
  p_prefix text, p_at timestamptz, p_actor text, p_force boolean DEFAULT false
) RETURNS timestamptz
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
  matches int;
  k core.api_keys%ROWTYPE;
  effective timestamptz;
  other_admins int;
BEGIN
  IF p_prefix IS NULL OR p_prefix !~ '^[0-9a-f]{8,64}$' THEN
    RAISE EXCEPTION 'key id must be 8 to 64 lowercase hex digits' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  IF p_actor IS NULL OR p_actor = '' THEN RAISE EXCEPTION 'actor required'; END IF;
  SELECT count(*) INTO matches FROM core.api_keys WHERE encode(key_sha256, 'hex') LIKE p_prefix || '%';
  IF matches = 0 THEN RAISE EXCEPTION 'no key with id %', p_prefix USING ERRCODE = 'no_data_found'; END IF;
  IF matches > 1 THEN
    RAISE EXCEPTION 'key id % is ambiguous (% keys)', p_prefix, matches USING ERRCODE = 'too_many_rows';
  END IF;
  SELECT * INTO k FROM core.api_keys WHERE encode(key_sha256, 'hex') LIKE p_prefix || '%' FOR UPDATE;
  IF k.revoked_at IS NOT NULL OR (k.expires_at IS NOT NULL AND k.expires_at <= now()) THEN
    RAISE EXCEPTION 'key % has already ended', p_prefix USING ERRCODE = 'object_not_in_prerequisite_state';
  END IF;
  effective := greatest(now(), coalesce(p_at, now()));
  IF 'admin' = ANY (k.roles) AND NOT coalesce(p_force, false) THEN
    SELECT count(*) INTO other_admins FROM core.api_keys o
     WHERE o.key_sha256 <> k.key_sha256 AND 'admin' = ANY (o.roles) AND o.revoked_at IS NULL
       AND (o.expires_at IS NULL OR o.expires_at > effective);
    IF other_admins = 0 THEN
      RAISE EXCEPTION 'key % is the last active admin key; pass force to revoke it', p_prefix
        USING ERRCODE = 'restrict_violation';
    END IF;
  END IF;
  IF effective <= now() THEN
    UPDATE core.api_keys SET revoked_at = now() WHERE key_sha256 = k.key_sha256;
    effective := now();
    INSERT INTO core.api_key_events (action, key_sha256, principal, actor, detail)
    VALUES ('revoke', k.key_sha256, k.principal, p_actor, jsonb_build_object('forced', p_force));
  ELSE
    UPDATE core.api_keys
       SET expires_at = least(coalesce(expires_at, 'infinity'::timestamptz), effective)
     WHERE key_sha256 = k.key_sha256
    RETURNING expires_at INTO effective;
    INSERT INTO core.api_key_events (action, key_sha256, principal, actor, detail)
    VALUES ('schedule_revoke', k.key_sha256, k.principal, p_actor,
            jsonb_build_object('at', effective, 'forced', p_force));
  END IF;
  RETURN effective;
END $$;

ALTER FUNCTION core.revoke_api_key_at(text, timestamptz, text, boolean) OWNER TO queue_owner;
REVOKE ALL ON FUNCTION core.revoke_api_key_at(text, timestamptz, text, boolean) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION core.revoke_api_key_at(text, timestamptz, text, boolean) TO api_role;

-- register_api_key with a grace period (see 120 for the rest of the contract). Superuser only.
DROP FUNCTION IF EXISTS core.register_api_key(text, text, text[]);

CREATE OR REPLACE FUNCTION core.register_api_key(
  p_sha256 text, p_principal text, p_roles text[], p_grace interval DEFAULT NULL
) RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
  h bytea;
  old_principal text;
  old_roles text[];
  old_revoked timestamptz;
  old_expires timestamptz;
  old record;
  ends timestamptz;
BEGIN
  IF p_sha256 IS NULL OR p_sha256 !~ '^[0-9a-f]{64}$' THEN
    RAISE EXCEPTION 'key hash must be 64 lowercase hex characters';
  END IF;
  IF p_principal IS NULL OR p_principal = '' THEN RAISE EXCEPTION 'principal required'; END IF;
  IF p_roles IS NULL OR cardinality(p_roles) = 0 THEN RAISE EXCEPTION 'roles required'; END IF;
  IF p_grace IS NOT NULL AND p_grace <= interval '0' THEN
    RAISE EXCEPTION 'grace must be positive';
  END IF;
  h := decode(p_sha256, 'hex');
  SELECT principal, roles, revoked_at, expires_at
    INTO old_principal, old_roles, old_revoked, old_expires
    FROM core.api_keys WHERE key_sha256 = h;
  IF FOUND THEN
    IF old_revoked IS NOT NULL THEN
      RAISE EXCEPTION 'key is already registered and revoked' USING ERRCODE = 'unique_violation';
    END IF;
    IF old_expires IS NOT NULL AND old_expires <= now() THEN
      RAISE EXCEPTION 'key is already registered and expired' USING ERRCODE = 'unique_violation';
    END IF;
    IF old_principal <> p_principal OR NOT (old_roles <@ p_roles AND p_roles <@ old_roles) THEN
      RAISE EXCEPTION 'key is already registered with another principal or roles'
        USING ERRCODE = 'unique_violation';
    END IF;
    RETURN false;
  END IF;
  INSERT INTO core.api_keys (key_sha256, principal, roles, bootstrap)
  VALUES (h, p_principal, p_roles, true);
  IF p_grace IS NOT NULL THEN
    FOR old IN
      SELECT key_sha256, expires_at FROM core.api_keys
       WHERE principal = p_principal AND bootstrap AND key_sha256 <> h AND revoked_at IS NULL
         AND (expires_at IS NULL OR expires_at > now() + p_grace)
         FOR UPDATE
    LOOP
      ends := now() + p_grace;
      UPDATE core.api_keys SET expires_at = ends WHERE key_sha256 = old.key_sha256;
      INSERT INTO core.api_key_events (action, key_sha256, principal, actor, detail)
      VALUES ('bootstrap_supersede', old.key_sha256, p_principal, 'bootstrap',
              jsonb_build_object('replaced_by', encode(h, 'hex'), 'ends', ends));
    END LOOP;
  END IF;
  RETURN true;
END $$;

ALTER FUNCTION core.register_api_key(text, text, text[], interval) OWNER TO queue_owner;
REVOKE ALL ON FUNCTION core.register_api_key(text, text, text[], interval) FROM PUBLIC;
