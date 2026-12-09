-- Key expiry and rotation. A key with expires_at in the past no longer authenticates (the
-- lookup in the API and in serve checks it); NULL means it never expires.
--   create_api_key(principal, roles, expires_in)  like the two-argument form, with a lifetime.
--   rotate_api_key(principal, grace, expires_in, roles)  issues a new key and shortens every other
--       active key of the principal to expire after `grace` (never lengthening an earlier expiry).
--       The new key gets `expires_in`, else the lifetime (expires_at - created_at) of the newest
--       active key if it had one, else none. Its roles are `roles`, else the roles shared by all
--       active keys of the principal; differing role sets raise invalid_parameter_value (22023).
--       Returns the new plaintext key.
ALTER TABLE core.api_keys ADD COLUMN IF NOT EXISTS expires_at timestamptz;

CREATE OR REPLACE FUNCTION core.create_api_key(
  p_principal text, p_roles text[], p_expires_in interval
) RETURNS text
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE k text;
BEGIN
  IF p_principal IS NULL OR p_principal = '' THEN RAISE EXCEPTION 'principal required'; END IF;
  IF p_roles IS NULL OR cardinality(p_roles) = 0 THEN RAISE EXCEPTION 'roles required'; END IF;
  IF p_expires_in IS NOT NULL AND p_expires_in <= interval '0' THEN
    RAISE EXCEPTION 'expires_in must be positive';
  END IF;
  k := 'pk_' || replace(gen_random_uuid()::text || gen_random_uuid()::text, '-', '');
  INSERT INTO core.api_keys (key_sha256, principal, roles, expires_at)
  VALUES (sha256(convert_to(k, 'UTF8')), p_principal, p_roles, now() + p_expires_in);
  RETURN k;
END $$;

-- Replaces the earlier two-argument form so a call with two arguments stays unambiguous.
DROP FUNCTION IF EXISTS core.rotate_api_key(text, interval);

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
     SET expires_at = least(coalesce(expires_at, 'infinity'::timestamptz), now() + p_grace)
   WHERE principal = p_principal AND revoked_at IS NULL
     AND (expires_at IS NULL OR expires_at > now());
  INSERT INTO core.api_keys (key_sha256, principal, roles, expires_at)
  VALUES (new_hash, p_principal, new_roles, now() + lifetime);
  RETURN k;
END $$;

ALTER FUNCTION core.create_api_key(text, text[], interval) OWNER TO queue_owner;
ALTER FUNCTION core.rotate_api_key(text, interval, interval, text[]) OWNER TO queue_owner;
REVOKE ALL ON FUNCTION core.create_api_key(text, text[], interval),
                       core.rotate_api_key(text, interval, interval, text[]) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION core.create_api_key(text, text[], interval),
                          core.rotate_api_key(text, interval, interval, text[]) TO api_role;
