-- Key expiry and rotation. A key with expires_at in the past no longer authenticates (the
-- lookup in the API and in serve checks it); NULL means it never expires.
--   create_api_key(principal, roles, expires_in)  like the two-argument form, with a lifetime.
--   rotate_api_key(principal, grace)              issues a new key with the roles of the
--       principal's newest active key and shortens every other active key of the principal to
--       expire after `grace` (never lengthening an earlier expiry). Returns the new plaintext key.
ALTER TABLE core.api_keys ADD COLUMN IF NOT EXISTS expires_at timestamptz;

CREATE OR REPLACE FUNCTION core.create_api_key(
  p_principal text, p_roles text[], p_expires_in interval
) RETURNS text
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE k text;
BEGIN
  IF p_principal IS NULL OR p_principal = '' THEN RAISE EXCEPTION 'principal required'; END IF;
  IF p_expires_in IS NOT NULL AND p_expires_in <= interval '0' THEN
    RAISE EXCEPTION 'expires_in must be positive';
  END IF;
  k := 'pk_' || replace(gen_random_uuid()::text || gen_random_uuid()::text, '-', '');
  INSERT INTO core.api_keys (key_sha256, principal, roles, expires_at)
  VALUES (sha256(convert_to(k, 'UTF8')), p_principal, p_roles, now() + p_expires_in);
  RETURN k;
END $$;

CREATE OR REPLACE FUNCTION core.rotate_api_key(p_principal text, p_grace interval) RETURNS text
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
  k text;
  new_hash bytea;
  new_roles text[];
BEGIN
  IF p_grace IS NULL OR p_grace <= interval '0' THEN RAISE EXCEPTION 'grace must be positive'; END IF;
  SELECT roles INTO new_roles FROM core.api_keys
   WHERE principal = p_principal AND revoked_at IS NULL
     AND (expires_at IS NULL OR expires_at > now())
   ORDER BY created_at DESC LIMIT 1;
  IF NOT FOUND THEN
    RAISE EXCEPTION 'no active key for principal %', p_principal USING ERRCODE = 'no_data_found';
  END IF;
  k := 'pk_' || replace(gen_random_uuid()::text || gen_random_uuid()::text, '-', '');
  new_hash := sha256(convert_to(k, 'UTF8'));
  UPDATE core.api_keys
     SET expires_at = least(coalesce(expires_at, 'infinity'::timestamptz), now() + p_grace)
   WHERE principal = p_principal AND revoked_at IS NULL
     AND (expires_at IS NULL OR expires_at > now());
  INSERT INTO core.api_keys (key_sha256, principal, roles) VALUES (new_hash, p_principal, new_roles);
  RETURN k;
END $$;

ALTER FUNCTION core.create_api_key(text, text[], interval) OWNER TO queue_owner;
ALTER FUNCTION core.rotate_api_key(text, interval)         OWNER TO queue_owner;
REVOKE ALL ON FUNCTION core.create_api_key(text, text[], interval),
                       core.rotate_api_key(text, interval) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION core.create_api_key(text, text[], interval),
                          core.rotate_api_key(text, interval) TO api_role;
