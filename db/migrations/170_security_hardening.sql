-- Security hardening of the key and definer functions.
--   Revocation push: every function that ends a key or shortens its life sends
--   pg_notify('peyto_api_keys', <sha256 hex of the key>) (an empty payload when several keys
--   changed, i.e. rotate), so serve evicts it from its principal cache at once instead of waiting
--   for the TTL. Notifications are delivered when the transaction commits.
--   core.create_api_key(text, text[]) is dropped: it accepted an empty role list and no caller
--   needs it (the three-argument form checks and takes an optional lifetime).
--   The HTTP revoke now goes through core.revoke_api_key_at (last-admin guard), so api_role no
--   longer needs the unguarded core.revoke_api_key(bytea, text).
--   rotate_api_key marks the keys it shortens end_scheduled, so the last-admin guard of
--   revoke_api_key_at no longer counts them as cover.
--   Two definer functions that had `core` in their search_path get `pg_catalog, pg_temp`; every
--   table they touch is schema-qualified.
--   monitoring.record_cron_* move from the LOGIN role monitor_role to a NOLOGIN owner.

DROP FUNCTION IF EXISTS core.create_api_key(text, text[]);

CREATE OR REPLACE FUNCTION core.revoke_api_key(p_key_sha256 bytea, p_actor text DEFAULT 'api')
RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE who text;
BEGIN
  UPDATE core.api_keys SET revoked_at = now()
   WHERE key_sha256 = p_key_sha256 AND revoked_at IS NULL
  RETURNING principal INTO who;
  IF FOUND THEN
    INSERT INTO core.api_key_events (action, key_sha256, principal, actor)
    VALUES ('revoke', p_key_sha256, who, coalesce(nullif(p_actor, ''), 'api'));
    PERFORM pg_notify('peyto_api_keys', encode(p_key_sha256, 'hex'));
  END IF;
  RETURN FOUND;
END $$;

CREATE OR REPLACE FUNCTION core.revoke_api_key_at(
  p_prefix text, p_at timestamptz, p_grace interval, p_actor text, p_force boolean DEFAULT false
) RETURNS timestamptz
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
  matches int;
  k core.api_keys%ROWTYPE;
  effective timestamptz;
  other_admins int;
  previous timestamptz;
BEGIN
  IF p_prefix IS NULL OR p_prefix !~ '^[0-9a-f]{8,64}$' THEN
    RAISE EXCEPTION 'key id must be 8 to 64 lowercase hex digits' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  IF p_at IS NOT NULL AND p_grace IS NOT NULL THEN
    RAISE EXCEPTION 'give p_at or p_grace, not both' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  IF p_grace IS NOT NULL AND p_grace <= interval '0' THEN
    RAISE EXCEPTION 'grace must be positive' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  IF p_actor IS NULL OR p_actor = '' THEN RAISE EXCEPTION 'actor required'; END IF;
  PERFORM pg_advisory_xact_lock(hashtext('peyto.admin_keys'));
  SELECT count(*) INTO matches FROM core.api_keys WHERE encode(key_sha256, 'hex') LIKE p_prefix || '%';
  IF matches = 0 THEN RAISE EXCEPTION 'no key with id %', p_prefix USING ERRCODE = 'no_data_found'; END IF;
  IF matches > 1 THEN
    RAISE EXCEPTION 'key id % is ambiguous (% keys)', p_prefix, matches USING ERRCODE = 'too_many_rows';
  END IF;
  SELECT * INTO k FROM core.api_keys WHERE encode(key_sha256, 'hex') LIKE p_prefix || '%' FOR UPDATE;
  IF k.revoked_at IS NOT NULL OR (k.expires_at IS NOT NULL AND k.expires_at <= now()) THEN
    RAISE EXCEPTION 'key % has already ended', p_prefix USING ERRCODE = 'object_not_in_prerequisite_state';
  END IF;
  effective := greatest(now(), coalesce(p_at, now() + coalesce(p_grace, interval '0')));
  IF 'admin' = ANY (k.roles) AND NOT coalesce(p_force, false) THEN
    SELECT count(*) INTO other_admins FROM core.api_keys o
     WHERE o.key_sha256 <> k.key_sha256 AND 'admin' = ANY (o.roles) AND o.revoked_at IS NULL
       AND (o.expires_at IS NULL OR (o.expires_at > effective AND NOT o.end_scheduled));
    IF other_admins = 0 THEN
      RAISE EXCEPTION 'key % would leave no admin key that stays active; pass force', p_prefix
        USING ERRCODE = 'restrict_violation';
    END IF;
  END IF;
  IF effective <= now() THEN
    UPDATE core.api_keys SET revoked_at = now() WHERE key_sha256 = k.key_sha256;
    INSERT INTO core.api_key_events (action, key_sha256, principal, actor, detail)
    VALUES ('revoke', k.key_sha256, k.principal, p_actor, jsonb_build_object('forced', p_force));
    PERFORM pg_notify('peyto_api_keys', encode(k.key_sha256, 'hex'));
    RETURN now();
  END IF;
  previous := k.expires_at;
  UPDATE core.api_keys
     SET expires_at = least(coalesce(expires_at, 'infinity'::timestamptz), effective),
         end_scheduled = true
   WHERE key_sha256 = k.key_sha256
  RETURNING expires_at INTO effective;
  -- An earlier end that was already set stays; then nothing changed and nothing is recorded.
  IF previous IS DISTINCT FROM effective THEN
    INSERT INTO core.api_key_events (action, key_sha256, principal, actor, detail)
    VALUES ('schedule_revoke', k.key_sha256, k.principal, p_actor,
            jsonb_build_object('at', effective, 'forced', p_force));
  END IF;
  PERFORM pg_notify('peyto_api_keys', encode(k.key_sha256, 'hex'));
  RETURN effective;
END $$;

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
    -- Registering the same secret again proves it is a bootstrap key (also one stored before 160).
    UPDATE core.api_keys SET bootstrap = true WHERE key_sha256 = h AND NOT bootstrap;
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
      UPDATE core.api_keys SET expires_at = ends, end_scheduled = true
       WHERE key_sha256 = old.key_sha256;
      INSERT INTO core.api_key_events (action, key_sha256, principal, actor, detail)
      VALUES ('bootstrap_supersede', old.key_sha256, p_principal, 'bootstrap',
              jsonb_build_object('replaced_by', encode(h, 'hex'), 'ends', ends));
      PERFORM pg_notify('peyto_api_keys', encode(old.key_sha256, 'hex'));
    END LOOP;
  END IF;
  RETURN true;
END $$;

CREATE OR REPLACE FUNCTION core.rotate_api_key(
  p_principal text, p_grace interval, p_expires_in interval DEFAULT NULL, p_roles text[] DEFAULT NULL
) RETURNS text
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
  k text;
  new_hash bytea;
  new_roles text[];
  newest_created timestamptz;
  newest_expires timestamptz;
  role_sets int;
  lifetime interval;
BEGIN
  IF p_grace IS NULL OR p_grace <= interval '0' THEN RAISE EXCEPTION 'grace must be positive'; END IF;
  IF p_expires_in IS NOT NULL AND p_expires_in <= interval '0' THEN
    RAISE EXCEPTION 'expires_in must be positive';
  END IF;
  IF p_roles IS NOT NULL AND cardinality(p_roles) = 0 THEN RAISE EXCEPTION 'roles required'; END IF;
  SELECT roles, created_at, expires_at INTO new_roles, newest_created, newest_expires
    FROM core.api_keys
   WHERE principal = p_principal AND revoked_at IS NULL
     AND (expires_at IS NULL OR expires_at > now())
   ORDER BY created_at DESC LIMIT 1;
  IF NOT FOUND THEN
    RAISE EXCEPTION 'no active key for principal %', p_principal USING ERRCODE = 'no_data_found';
  END IF;
  IF p_roles IS NOT NULL THEN
    new_roles := p_roles;
  ELSE
    SELECT count(DISTINCT (SELECT array_agg(r ORDER BY r) FROM unnest(roles) AS r)) INTO role_sets
      FROM core.api_keys
     WHERE principal = p_principal AND revoked_at IS NULL
       AND (expires_at IS NULL OR expires_at > now());
    IF role_sets > 1 THEN
      RAISE EXCEPTION 'active keys of principal % have different roles; pass roles explicitly',
        p_principal USING ERRCODE = 'invalid_parameter_value';
    END IF;
  END IF;
  -- The new key lives as long as the newest active key was meant to, unless overridden.
  lifetime := coalesce(p_expires_in, newest_expires - newest_created);
  k := 'pk_' || replace(gen_random_uuid()::text || gen_random_uuid()::text, '-', '');
  new_hash := sha256(convert_to(k, 'UTF8'));
  UPDATE core.api_keys
     SET expires_at = least(coalesce(expires_at, 'infinity'::timestamptz), now() + p_grace),
         end_scheduled = true
   WHERE principal = p_principal AND revoked_at IS NULL
     AND (expires_at IS NULL OR expires_at > now());
  INSERT INTO core.api_keys (key_sha256, principal, roles, expires_at)
  VALUES (new_hash, p_principal, new_roles, now() + lifetime);
  -- Several keys changed: an empty payload tells listeners to forget every cached key.
  PERFORM pg_notify('peyto_api_keys', '');
  RETURN k;
END $$;

REVOKE EXECUTE ON FUNCTION core.revoke_api_key(bytea, text) FROM api_role;

ALTER FUNCTION core.record_run_manifest(uuid, text, int, jsonb) SET search_path = pg_catalog, pg_temp;
ALTER FUNCTION core.pin_job_model_version(uuid, text, int, int) SET search_path = pg_catalog, pg_temp;

DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'monitor_owner') THEN
    CREATE ROLE monitor_owner NOLOGIN;
  END IF;
END $$;
-- What the two functions touch: the cron rows of the retrain ledger, and the chain they check.
GRANT USAGE ON SCHEMA core, monitoring TO monitor_owner;
GRANT SELECT ON core.chains TO monitor_owner;
GRANT SELECT, INSERT ON monitoring.retrains TO monitor_owner;
-- A new owner needs CREATE on the schema while the owner changes; it is taken back right after.
GRANT CREATE ON SCHEMA monitoring TO monitor_owner;
ALTER FUNCTION monitoring.record_cron_retrain(text, text, timestamptz, uuid, text)
  OWNER TO monitor_owner;
ALTER FUNCTION monitoring.record_cron_superseded(text, text, timestamptz, text)
  OWNER TO monitor_owner;
REVOKE CREATE ON SCHEMA monitoring FROM monitor_owner;
