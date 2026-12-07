-- Spec storage, API keys and calendars (database: forecast_app, schema: core), owned by queue_owner.
--   core.specs / core.spec_versions   immutable spec versions; content_hash dedups re-registration
--   core.api_keys                     sha256 of the key only; plaintext is shown once at creation
--   core.calendars                    listed days of named calendars (PostgresCalendarSource)
-- Key randomness uses core gen_random_uuid() and sha256() (PG13+/PG11+), so no pgcrypto is needed.
CREATE TABLE IF NOT EXISTS core.specs (
  name           text        PRIMARY KEY,
  latest_version int         NOT NULL,
  created_at     timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS core.spec_versions (
  spec_name    text        NOT NULL REFERENCES core.specs (name),
  version      int         NOT NULL,
  content      jsonb       NOT NULL,
  content_hash bytea       NOT NULL,
  submitted_by text,
  created_at   timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (spec_name, version),
  UNIQUE (spec_name, content_hash)
);

CREATE TABLE IF NOT EXISTS core.api_keys (
  key_sha256 bytea       PRIMARY KEY,
  principal  text        NOT NULL,
  roles      text[]      NOT NULL
    CHECK (roles <@ ARRAY['viewer', 'modeler', 'approver', 'admin', 'service']::text[]),
  created_at timestamptz NOT NULL DEFAULT now(),
  revoked_at timestamptz
);

CREATE TABLE IF NOT EXISTS core.calendars (
  name text NOT NULL,
  day  date NOT NULL,
  PRIMARY KEY (name, day)
);

ALTER TABLE core.specs         OWNER TO queue_owner;
ALTER TABLE core.spec_versions OWNER TO queue_owner;
ALTER TABLE core.api_keys      OWNER TO queue_owner;
ALTER TABLE core.calendars     OWNER TO queue_owner;

-- Key management: the only write path to api_keys. The API enforces the admin role.
-- Returns the plaintext key once; only its sha256 is stored.
CREATE OR REPLACE FUNCTION core.create_api_key(p_principal text, p_roles text[]) RETURNS text
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE k text;
BEGIN
  IF p_principal IS NULL OR p_principal = '' THEN RAISE EXCEPTION 'principal required'; END IF;
  k := 'pk_' || replace(gen_random_uuid()::text || gen_random_uuid()::text, '-', '');
  INSERT INTO core.api_keys (key_sha256, principal, roles)
  VALUES (sha256(convert_to(k, 'UTF8')), p_principal, p_roles);
  RETURN k;
END $$;

-- Returns true when a live key was revoked now (false: unknown or already revoked).
CREATE OR REPLACE FUNCTION core.revoke_api_key(p_key_sha256 bytea) RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
  UPDATE core.api_keys SET revoked_at = now()
   WHERE key_sha256 = p_key_sha256 AND revoked_at IS NULL;
  RETURN FOUND;
END $$;

ALTER FUNCTION core.create_api_key(text, text[]) OWNER TO queue_owner;
ALTER FUNCTION core.revoke_api_key(bytea)        OWNER TO queue_owner;
REVOKE ALL ON FUNCTION core.create_api_key(text, text[]), core.revoke_api_key(bytea) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION core.create_api_key(text, text[]), core.revoke_api_key(bytea) TO api_role;

-- console_role is normally created by 050_console.sql, which runs later; create it here if absent.
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'console_role') THEN
    CREATE ROLE console_role LOGIN;
  END IF;
END $$;

REVOKE ALL ON core.specs, core.spec_versions, core.api_keys, core.calendars FROM PUBLIC;
GRANT USAGE ON SCHEMA core TO api_role, exp_role, inf_role, monitor_role, console_role;
GRANT SELECT, INSERT, UPDATE ON core.specs, core.spec_versions, core.calendars TO api_role;
GRANT SELECT ON core.api_keys TO api_role;
GRANT SELECT ON core.specs, core.spec_versions, core.calendars
  TO exp_role, inf_role, monitor_role, console_role;
