-- Cluster roles. Owners can't log in; services log in as exactly one of the *_role roles.
--   queue_owner        owns core.* and the queue functions
--   forecast_publisher owns forecast.* / forecast_stage.* and the publishing functions
--   api_role           control plane: creates chains/jobs, registers specs, cancels
--   exp_role, inf_role, monitor_role   consumers of the experiment / inference / monitoring queues
--   serve_role         online serving: reads forecasts, logs online requests
DO $$ DECLARE r text; BEGIN
  FOREACH r IN ARRAY ARRAY['queue_owner', 'forecast_publisher'] LOOP
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = r) THEN EXECUTE format('CREATE ROLE %I NOLOGIN', r); END IF;
  END LOOP;
  FOREACH r IN ARRAY ARRAY['api_role', 'exp_role', 'inf_role', 'monitor_role', 'serve_role'] LOOP
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = r) THEN EXECUTE format('CREATE ROLE %I LOGIN', r); END IF;
  END LOOP;
END $$;
