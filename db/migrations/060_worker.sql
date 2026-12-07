-- Worker results and fenced run manifests.
-- Results of non-official runs and backtests. Workers insert directly (no ledger: these are not
-- official forecasts); nothing can UPDATE/DELETE them.
CREATE TABLE IF NOT EXISTS forecast.adhoc_forecasts (
  spec text NOT NULL, origin timestamptz NOT NULL, job_id uuid NOT NULL, attempt int NOT NULL,
  purpose text NOT NULL, model_version int NOT NULL, series_id text NOT NULL,
  ds timestamptz NOT NULL, h int NOT NULL, yhat real, q10 real, q50 real, q90 real,
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (job_id, attempt, series_id, ds));

CREATE TABLE IF NOT EXISTS forecast.backtests (       -- one row per successful backtest attempt
  job_id uuid NOT NULL, attempt int NOT NULL, spec text NOT NULL, spec_version int NOT NULL,
  config_hash text NOT NULL, plugin text NOT NULL, plugin_version text NOT NULL,
  model_version int,                                   -- set when re-scoring a registered version
  origins timestamptz[] NOT NULL, metrics jsonb NOT NULL, champion_version int,
  champion_metrics jsonb, created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (job_id, attempt));

CREATE TABLE IF NOT EXISTS forecast.backtest_cells (
  job_id uuid NOT NULL, attempt int NOT NULL, scored text NOT NULL
    CHECK (scored IN ('candidate','benchmark','champion')),
  origin timestamptz NOT NULL, series_id text NOT NULL, ds timestamptz NOT NULL, h int NOT NULL,
  y double precision NOT NULL, yhat double precision, abs_err double precision,
  PRIMARY KEY (job_id, attempt, scored, origin, series_id, ds));

ALTER TABLE forecast.adhoc_forecasts OWNER TO forecast_publisher;
ALTER TABLE forecast.backtests       OWNER TO forecast_publisher;
ALTER TABLE forecast.backtest_cells  OWNER TO forecast_publisher;

-- exp_role had no access to the forecast schema until now.
GRANT USAGE ON SCHEMA forecast TO exp_role;
GRANT SELECT, INSERT ON forecast.adhoc_forecasts TO inf_role;
GRANT SELECT, INSERT ON forecast.backtests, forecast.backtest_cells TO exp_role;
GRANT SELECT ON forecast.adhoc_forecasts, forecast.backtests, forecast.backtest_cells
  TO api_role, console_role, monitor_role;

-- Merge a manifest into this attempt's run row. Fenced: only the worker holding the RUNNING job
-- at that attempt may write; otherwise returns false.
CREATE OR REPLACE FUNCTION core.record_run_manifest(p_job uuid, p_worker text, p_attempt int,
                                                    p_manifest jsonb) RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, core AS $$
DECLARE n int;
BEGIN
  UPDATE core.runs r SET manifest = r.manifest || p_manifest
   WHERE r.job_id = p_job AND r.attempt = p_attempt
     AND EXISTS (SELECT 1 FROM core.jobs j
                  WHERE j.id = p_job AND j.state = 'RUNNING'
                    AND j.worker_id = p_worker AND j.attempts = p_attempt);
  GET DIAGNOSTICS n = ROW_COUNT;
  RETURN n > 0;
END $$;

ALTER FUNCTION core.record_run_manifest(uuid, text, int, jsonb) OWNER TO queue_owner;
REVOKE ALL ON FUNCTION core.record_run_manifest(uuid, text, int, jsonb) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION core.record_run_manifest(uuid, text, int, jsonb)
  TO exp_role, inf_role, monitor_role;
