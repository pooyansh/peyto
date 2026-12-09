-- mlflow_role: the login MLflow uses for its own backend database (`mlflow`, created by
-- deploy/postgres-init.sql) instead of the superuser. It has no access to the application
-- database. MLflow creates and migrates its own tables, so on its database it needs to own the
-- public schema's CREATE right: owning the database gives that (PostgreSQL 15+ makes the database
-- owner the owner of `public`). The database may not exist (tests, other layouts): then only the
-- role is created. Tables an older stack created as the superuser keep their owner; move them
-- with ALTER TABLE ... OWNER TO mlflow_role or start from a fresh volume.
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'mlflow_role') THEN
    CREATE ROLE mlflow_role LOGIN;
  END IF;
  IF EXISTS (SELECT 1 FROM pg_database WHERE datname = 'mlflow') THEN
    ALTER DATABASE mlflow OWNER TO mlflow_role;
  END IF;
END $$;
