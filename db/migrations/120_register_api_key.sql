-- core.register_api_key: store a caller-supplied key (by sha256) so a deployment can seed its
-- first admin key from a secret. Owned like core.create_api_key. EXECUTE is NOT granted to any
-- login role: the bootstrap step connects as the migration superuser (a superuser needs no
-- grant), so a compromised api_role cannot register a key whose value it chose.
-- Returns true when the key was stored and false when it was already stored with the same
-- principal and roles. A different principal or role set, or a revoked or expired key, raises
-- unique_violation (23505) so the caller fails instead of silently keeping the old record.
-- expires_at is also added in 130; it is needed here because registration checks it.
ALTER TABLE core.api_keys ADD COLUMN IF NOT EXISTS expires_at timestamptz;

CREATE OR REPLACE FUNCTION core.register_api_key(p_sha256 text, p_principal text, p_roles text[])
RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
  h bytea;
  old_principal text;
  old_roles text[];
  old_revoked timestamptz;
  old_expires timestamptz;
BEGIN
  IF p_sha256 IS NULL OR p_sha256 !~ '^[0-9a-f]{64}$' THEN
    RAISE EXCEPTION 'key hash must be 64 lowercase hex characters';
  END IF;
  IF p_principal IS NULL OR p_principal = '' THEN RAISE EXCEPTION 'principal required'; END IF;
  IF p_roles IS NULL OR cardinality(p_roles) = 0 THEN RAISE EXCEPTION 'roles required'; END IF;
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
  INSERT INTO core.api_keys (key_sha256, principal, roles) VALUES (h, p_principal, p_roles);
  RETURN true;
END $$;

ALTER FUNCTION core.register_api_key(text, text, text[]) OWNER TO queue_owner;
REVOKE ALL ON FUNCTION core.register_api_key(text, text, text[]) FROM PUBLIC;
