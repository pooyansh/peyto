-- Least-privilege login for the serve process's Feast client. Serving only reads: the registry
-- (feature view definitions) and the online store. It has no access to the offline tables,
-- cannot write a registry or online row, and cannot create anything.
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'feast_serve') THEN
    CREATE ROLE feast_serve LOGIN;
  END IF;
END $$;

GRANT USAGE ON SCHEMA public, online TO feast_serve;

-- Registry and online tables are created by `feast` at apply time, after this migration.
ALTER DEFAULT PRIVILEGES FOR ROLE feast IN SCHEMA public GRANT SELECT ON TABLES TO feast_serve;
ALTER DEFAULT PRIVILEGES FOR ROLE feast IN SCHEMA online GRANT SELECT ON TABLES TO feast_serve;

-- Tables that already exist (a deployment that applied feast before this migration).
GRANT SELECT ON ALL TABLES IN SCHEMA public, online TO feast_serve;
