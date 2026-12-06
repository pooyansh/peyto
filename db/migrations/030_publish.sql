-- Publishing official forecasts without giving workers DDL rights or table write rights.
--   forecast.forecasts                  PARTITION BY LIST (spec)
--     forecast.forecasts_<spec>         PARTITION BY RANGE (origin)
--       forecast.forecasts_<spec>_<YYYYMMDD | YYYYMM>   per day (sub-daily grid) or month (daily+)
--   forecast.published (spec, origin)   PRIMARY KEY: one official forecast per spec and origin.
-- Partition count stays bounded at any cadence; uniqueness comes from the ledger, not partitions.
CREATE SCHEMA IF NOT EXISTS forecast       AUTHORIZATION forecast_publisher;
CREATE SCHEMA IF NOT EXISTS forecast_stage AUTHORIZATION forecast_publisher;

CREATE TABLE IF NOT EXISTS forecast.forecasts (
  spec          text        NOT NULL,
  origin        timestamptz NOT NULL,   -- start of the last complete period
  job_id        uuid        NOT NULL,
  attempt       int         NOT NULL,
  model_version int         NOT NULL,
  series_id     text        NOT NULL,
  ds            timestamptz NOT NULL,   -- start of the target period
  h             int         NOT NULL,   -- forecast lag in periods (gap+1 .. gap+H)
  yhat real, q10 real, q50 real, q90 real
) PARTITION BY LIST (spec);

CREATE TABLE IF NOT EXISTS forecast.published (
  spec          text        NOT NULL,
  origin        timestamptz NOT NULL,
  job_id        uuid        NOT NULL,
  attempt       int         NOT NULL,
  model_version int         NOT NULL,
  n_rows        int         NOT NULL,
  published_at  timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (spec, origin)
);

-- One row per registered spec: how its forecasts are range-partitioned.
CREATE TABLE IF NOT EXISTS forecast.spec_storage (
  spec        text PRIMARY KEY,
  granularity text NOT NULL CHECK (granularity IN ('day', 'month'))
);

-- Online request log written by serve (serve_role has INSERT here and nothing on forecasts).
CREATE TABLE IF NOT EXISTS forecast.online_requests (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(), at timestamptz NOT NULL DEFAULT now(),
  spec text NOT NULL, origin timestamptz NOT NULL, model_version int NOT NULL,
  series_ids text[] NOT NULL, overrides jsonb, response jsonb
);
ALTER TABLE forecast.forecasts       OWNER TO forecast_publisher;
ALTER TABLE forecast.published       OWNER TO forecast_publisher;
ALTER TABLE forecast.spec_storage    OWNER TO forecast_publisher;
ALTER TABLE forecast.online_requests OWNER TO forecast_publisher;

CREATE OR REPLACE FUNCTION core.stage_name(p_job uuid, p_attempt int) RETURNS text
LANGUAGE sql IMMUTABLE AS $$ SELECT 'stage_' || replace(p_job::text, '-', '') || '_a' || p_attempt $$;

-- Called by the API when a spec is registered. p_granularity: 'day' for sub-daily grids,
-- 'month' for daily and coarser grids (the API decides it from the spec's grid).
CREATE OR REPLACE FUNCTION core.register_spec_partition(p_spec text, p_granularity text) RETURNS text
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
  IF p_spec !~ '^[a-z][a-z0-9_]{0,40}$' THEN RAISE EXCEPTION 'invalid spec name %', p_spec; END IF;
  INSERT INTO forecast.spec_storage (spec, granularity) VALUES (p_spec, p_granularity)
  ON CONFLICT (spec) DO NOTHING;
  EXECUTE format('CREATE TABLE IF NOT EXISTS forecast.%I PARTITION OF forecast.forecasts
                  FOR VALUES IN (%L) PARTITION BY RANGE (origin)', 'forecasts_' || p_spec, p_spec);
  RETURN 'forecasts_' || p_spec;
END $$;

-- Create the origin range partitions covering [p_from, p_to). Idempotent. Run by the API at
-- registration, when a chain is created (for its origin) and in a daily sweep a few days ahead.
CREATE OR REPLACE FUNCTION core.ensure_origin_partitions(p_spec text, p_from timestamptz,
                                                         p_to timestamptz) RETURNS int
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp SET TimeZone = 'UTC' AS $$
DECLARE g text; step interval; b timestamptz; e timestamptz; n int := 0;
BEGIN
  SELECT granularity INTO g FROM forecast.spec_storage WHERE spec = p_spec;
  IF NOT FOUND THEN RAISE EXCEPTION 'spec % not registered', p_spec; END IF;
  step := CASE g WHEN 'day' THEN interval '1 day' ELSE interval '1 month' END;
  b := date_trunc(g, p_from);
  WHILE b < p_to LOOP
    e := b + step;
    EXECUTE format('CREATE TABLE IF NOT EXISTS forecast.%I PARTITION OF forecast.%I
                    FOR VALUES FROM (%L) TO (%L)',
                   'forecasts_' || p_spec || '_' || to_char(b, CASE g WHEN 'day' THEN 'YYYYMMDD' ELSE 'YYYYMM' END),
                   'forecasts_' || p_spec, b, e);
    n := n + 1;
    b := e;
  END LOOP;
  RETURN n;
END $$;

-- This attempt's staging table (fenced). Returns its qualified name, or NULL = lease lost.
CREATE OR REPLACE FUNCTION core.create_staging(p_job uuid, p_worker text, p_attempt int) RETURNS text
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE j record; t text := core.stage_name(p_job, p_attempt);
BEGIN
  SELECT spec_name, origin INTO j FROM core.jobs
   WHERE id = p_job AND state = 'RUNNING' AND worker_id = p_worker AND attempts = p_attempt
     AND kind = 'predict' AND purpose = 'official';
  IF NOT FOUND THEN RETURN NULL; END IF;
  EXECUTE format('CREATE TABLE IF NOT EXISTS forecast_stage.%I (LIKE forecast.forecasts,
                  CHECK (spec = %L AND origin = %L AND job_id = %L AND attempt = %s))',
                 t, j.spec_name, j.origin, p_job, p_attempt);
  EXECUTE format('GRANT SELECT, INSERT ON forecast_stage.%I TO inf_role', t);
  RETURN 'forecast_stage.' || t;
END $$;

-- Fenced publish + finish in the caller's transaction.
-- Returns 'published' | 'lease_lost' | 'already_published' | 'spec_not_registered'
-- (the last two finish the job FAILED).
CREATE OR REPLACE FUNCTION core.publish_forecast(p_job uuid, p_worker text, p_attempt int) RETURNS text
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE j record; t text := core.stage_name(p_job, p_attempt); n int;
BEGIN
  SELECT spec_name, origin, model_version INTO j FROM core.jobs
   WHERE id = p_job AND state = 'RUNNING' AND worker_id = p_worker AND attempts = p_attempt
   FOR UPDATE;                                     -- the reaper SKIPs locked rows
  IF NOT FOUND THEN RETURN 'lease_lost'; END IF;
  IF NOT EXISTS (SELECT 1 FROM forecast.spec_storage WHERE spec = j.spec_name) THEN
    PERFORM core.finish_job(p_job, 'FAILED', 'spec not registered', p_worker, p_attempt);
    RETURN 'spec_not_registered';
  END IF;
  EXECUTE format('SELECT count(*) FROM forecast_stage.%I', t) INTO n;
  -- The ledger row decides who publishes. A concurrent publisher of the same origin waits on the
  -- primary key, then sees the conflict.
  INSERT INTO forecast.published (spec, origin, job_id, attempt, model_version, n_rows)
  VALUES (j.spec_name, j.origin, p_job, p_attempt, j.model_version, n)
  ON CONFLICT (spec, origin) DO NOTHING;
  IF NOT FOUND THEN
    PERFORM core.finish_job(p_job, 'FAILED', 'already published for this spec and origin',
                            p_worker, p_attempt);
    RETURN 'already_published';
  END IF;
  EXECUTE format('INSERT INTO forecast.forecasts SELECT * FROM forecast_stage.%I', t);
  EXECUTE format('DROP TABLE forecast_stage.%I', t);   -- spent: the rows now live in forecasts
  PERFORM core.finish_job(p_job, 'SUCCEEDED', NULL, p_worker, p_attempt);
  RETURN 'published';
END $$;

-- Drop an attempt's staging table. Fenced: refused while that attempt is live and held by another
-- worker. The holder may drop its own; anyone may drop a dead attempt's table. Published rows are
-- never in forecast_stage, so this can't remove published data.
CREATE OR REPLACE FUNCTION core.discard_staging(p_job uuid, p_worker text, p_attempt int) RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE t text := core.stage_name(p_job, p_attempt);
BEGIN
  IF EXISTS (SELECT 1 FROM core.jobs WHERE id = p_job AND state = 'RUNNING'
                AND attempts = p_attempt AND worker_id IS DISTINCT FROM p_worker) THEN
    RETURN false;
  END IF;
  EXECUTE format('DROP TABLE IF EXISTS forecast_stage.%I', t);
  RETURN true;
END $$;

ALTER FUNCTION core.register_spec_partition(text, text)                          OWNER TO forecast_publisher;
ALTER FUNCTION core.ensure_origin_partitions(text, timestamptz, timestamptz)     OWNER TO forecast_publisher;
ALTER FUNCTION core.create_staging(uuid, text, int)                              OWNER TO forecast_publisher;
ALTER FUNCTION core.publish_forecast(uuid, text, int)                            OWNER TO forecast_publisher;
ALTER FUNCTION core.discard_staging(uuid, text, int)                             OWNER TO forecast_publisher;
REVOKE ALL ON FUNCTION core.register_spec_partition(text, text),
  core.ensure_origin_partitions(text, timestamptz, timestamptz), core.create_staging(uuid, text, int),
  core.publish_forecast(uuid, text, int), core.discard_staging(uuid, text, int) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION core.register_spec_partition(text, text),
  core.ensure_origin_partitions(text, timestamptz, timestamptz) TO api_role;
GRANT USAGE ON SCHEMA forecast, forecast_stage TO inf_role, serve_role, monitor_role, api_role;
GRANT EXECUTE ON FUNCTION core.create_staging(uuid, text, int), core.publish_forecast(uuid, text, int),
  core.discard_staging(uuid, text, int) TO inf_role;
GRANT SELECT ON forecast.forecasts, forecast.published TO serve_role, monitor_role, api_role;
GRANT INSERT ON forecast.online_requests TO serve_role;

-- Deferred from 020_queue_functions.sql: publish row-locks jobs (FOR UPDATE needs UPDATE on a
-- column) and finishes them through the fenced queue function.
GRANT SELECT, UPDATE (heartbeat_at) ON core.jobs TO forecast_publisher;
GRANT EXECUTE ON FUNCTION core.finish_job(uuid, text, text, text, int) TO forecast_publisher;
