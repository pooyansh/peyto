-- Job queue tables (database: forecast_app, schema: core), owned by queue_owner.
-- scheduled_at = when the scheduler fired; it only determines origin.
-- origin       = start of the last complete period of the spec's grid at scheduled_at:
--                the latest period with end + data_lag <= scheduled_at (history ends there;
--                targets are the periods after it). Keys, the ledger and partitions use it.
-- as_of        = point-in-time of every Feast read, fixed when an ATTEMPT is claimed and recorded
--                in core.runs. A retry after a late load therefore reads the new data. Reruns pin
--                the as_of recorded by the attempt they reproduce (pin_as_of = true).
CREATE SCHEMA IF NOT EXISTS core AUTHORIZATION queue_owner;

CREATE TABLE IF NOT EXISTS core.chains (
  id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  spec_name       text NOT NULL,
  origin          timestamptz NOT NULL,          -- a period start of the spec's grid
  scheduled_at    timestamptz,                   -- NULL for backfills submitted by origin
  steps           text[] NOT NULL,
  job_ids         uuid[] NOT NULL DEFAULT '{}',  -- in step order; a step may reuse an existing job
  purpose         text NOT NULL DEFAULT 'official',
  idempotency_key text UNIQUE,
  submitted_by    text,
  created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS core.jobs (
  id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  queue           text NOT NULL CHECK (queue IN ('experiment','inference','monitoring')),
  kind            text NOT NULL CHECK (kind IN ('backtest','train','predict','evaluate','materialize')),
  spec_name       text,                          -- NULL only for cross-spec materialize jobs
  spec_version    int,
  origin          timestamptz,                   -- period start; keys and the ledger use it
  scheduled_at    timestamptz,
  as_of           timestamptz,                   -- set at each claim unless pinned
  pin_as_of       boolean NOT NULL DEFAULT false,-- reruns: replay the recorded as_of
  not_before      timestamptz,                   -- deferred (e.g. stale history): not claimable before
  deferrals       int  NOT NULL DEFAULT 0,       -- deferred attempts don't count toward max attempts
  attempt_base    int  NOT NULL DEFAULT 0,       -- attempts at the last resend: attempt numbers stay
                                                 -- unique (fencing tokens, core.runs) but count from here
  payload         jsonb NOT NULL DEFAULT '{}',
  model_version   int,
  purpose         text NOT NULL DEFAULT 'official'
                  CHECK (purpose IN ('official','adhoc','rerun','shadow','dry_run')),
  image_tag       text,
  chain_id        uuid REFERENCES core.chains(id),
  depends_on      uuid[] NOT NULL DEFAULT '{}',
  priority        int  NOT NULL DEFAULT 100,
  state           text NOT NULL DEFAULT 'PENDING'
                  CHECK (state IN ('PENDING','RUNNING','SUCCEEDED','FAILED','CANCELLED','UPSTREAM_FAILED')),
  idempotency_key text UNIQUE,
  attempts        int  NOT NULL DEFAULT 0,
  worker_id       text,
  heartbeat_at    timestamptz,
  error           text,
  submitted_by    text,
  created_at      timestamptz NOT NULL DEFAULT now(),
  started_at      timestamptz,
  finished_at     timestamptz,
  CHECK (spec_name IS NOT NULL OR kind = 'materialize')
);
ALTER TABLE core.chains OWNER TO queue_owner;
ALTER TABLE core.jobs   OWNER TO queue_owner;
CREATE INDEX IF NOT EXISTS jobs_claim_ix   ON core.jobs (queue, state, priority, created_at);
CREATE INDEX IF NOT EXISTS jobs_deps_ix    ON core.jobs USING gin (depends_on);
CREATE INDEX IF NOT EXISTS jobs_running_ix ON core.jobs (heartbeat_at) WHERE state = 'RUNNING';

-- One row per attempt: the "run" (OpenLineage runId, MLflow tag). Records the as_of it read at.
CREATE TABLE IF NOT EXISTS core.runs (
  id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  job_id      uuid NOT NULL REFERENCES core.jobs(id),
  attempt     int  NOT NULL,
  worker_id   text NOT NULL,
  as_of       timestamptz NOT NULL,
  started_at  timestamptz NOT NULL DEFAULT now(),
  finished_at timestamptz,
  outcome     text CHECK (outcome IN ('SUCCEEDED','FAILED','CANCELLED','deferred','lease_expired')),
  manifest    jsonb NOT NULL DEFAULT '{}',
  UNIQUE (job_id, attempt)
);
ALTER TABLE core.runs OWNER TO queue_owner;
