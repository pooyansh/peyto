-- Least-privilege login for the workers' Feast client (STO-3). The `feast` role (used by the
-- one-shot feast-apply service) owns the registry and the online tables; workers read the
-- registry and the offline tables, write materialized values and the registry's
-- materialization intervals, and never change the schema.
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'feast_worker') THEN
    CREATE ROLE feast_worker LOGIN;
  END IF;
END $$;

GRANT USAGE ON SCHEMA public, online TO feast_worker;
-- CREATE: get_historical_features uploads the entity frame as a temporary table here.
GRANT USAGE, CREATE ON SCHEMA features TO feast_worker;
GRANT SELECT ON features.target_values, features.entity_static TO feast_worker;

-- Registry and online tables are created by `feast` at apply time, after this migration.
ALTER DEFAULT PRIVILEGES FOR ROLE feast IN SCHEMA public
  GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO feast_worker;
ALTER DEFAULT PRIVILEGES FOR ROLE feast IN SCHEMA online
  GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO feast_worker;
