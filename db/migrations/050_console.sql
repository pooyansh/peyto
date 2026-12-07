-- Read-only operator console. console_role can log in and SELECT the tables the console shows;
-- it owns nothing and has no INSERT/UPDATE/DELETE or EXECUTE anywhere.
--   core.*       chains, jobs, runs, promotions  (queue, chains, leases, attempts, champions)
--   forecast.*   published (ledger) and forecasts (a few rows for one spec + origin)
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'console_role') THEN
    CREATE ROLE console_role LOGIN;
  END IF;
END $$;

GRANT USAGE ON SCHEMA core, forecast TO console_role;
GRANT SELECT ON core.chains, core.jobs, core.runs, core.promotions TO console_role;
GRANT SELECT ON forecast.published, forecast.forecasts TO console_role;
