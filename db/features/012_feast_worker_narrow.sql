-- Narrow feast_worker (011 granted SELECT/INSERT/UPDATE/DELETE on every table `feast` creates).
-- Workers read the registry and the online tables; materialize writes only the online values
-- (INSERT/UPDATE, never DELETE). The few registry tables materialization writes are granted by
-- peyto-feast-apply after it applies the repo, as their owner (they exist only after an apply).
ALTER DEFAULT PRIVILEGES FOR ROLE feast IN SCHEMA public REVOKE ALL ON TABLES FROM feast_worker;
ALTER DEFAULT PRIVILEGES FOR ROLE feast IN SCHEMA public GRANT SELECT ON TABLES TO feast_worker;
ALTER DEFAULT PRIVILEGES FOR ROLE feast IN SCHEMA online REVOKE ALL ON TABLES FROM feast_worker;
ALTER DEFAULT PRIVILEGES FOR ROLE feast IN SCHEMA online
  GRANT SELECT, INSERT, UPDATE ON TABLES TO feast_worker;

-- Tables that already exist (a deployment that applied 011 before this migration).
REVOKE ALL ON ALL TABLES IN SCHEMA public, online FROM feast_worker;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO feast_worker;
GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA online TO feast_worker;
