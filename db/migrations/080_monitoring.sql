-- Monitoring: scored accuracy, per-origin skill, data checks, alerts, the retrain ledger and
-- component heartbeats.
-- monitor_role appends accuracy, origin skill and data checks (INSERT/SELECT only: no
-- UPDATE/DELETE, so a re-score at a later as_of is a new row, never an update), opens/resolves
-- alerts, keeps the retrain ledger and upserts heartbeats (UPDATE on those tables only) and
-- the breach streaks of alert rules (also DELETE).
-- api_role and console_role read.
CREATE SCHEMA IF NOT EXISTS monitoring;

CREATE TABLE monitoring.accuracy (
  spec          text        NOT NULL,
  origin        timestamptz NOT NULL,
  model_version int         NOT NULL,
  series_id     text        NOT NULL,
  ds            timestamptz NOT NULL,
  h             int         NOT NULL,
  y             float8      NOT NULL,
  yhat          float8      NOT NULL,
  abs_err       float8      NOT NULL,
  as_of         timestamptz NOT NULL,
  job_id        uuid        NOT NULL,
  PRIMARY KEY (spec, origin, model_version, series_id, ds, as_of)
);

-- One row per (spec, origin, model_version, as_of) of an evaluate run: the skill of that model
-- version's forecasts of the origin against seasonal-naive, over the cells matured at as_of.
-- fully_matured: every cell of the origin (all series, all horizons) had matured. The decay
-- trigger counts only fully matured origins of the current champion's version; the latest as_of
-- of an origin wins.
CREATE TABLE monitoring.origin_skill (
  spec          text        NOT NULL,
  origin        timestamptz NOT NULL,
  model_version int         NOT NULL,
  as_of         timestamptz NOT NULL,
  skill         float8,
  matured_cells int         NOT NULL,
  total_cells   int         NOT NULL,
  fully_matured boolean     NOT NULL,
  job_id        uuid        NOT NULL,
  PRIMARY KEY (spec, origin, model_version, as_of)
);

CREATE TABLE monitoring.data_checks (
  id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  spec       text        NOT NULL,
  check_name text        NOT NULL,
  key        text        NOT NULL DEFAULT '',
  value      float8,
  as_of      timestamptz NOT NULL,
  details    jsonb       NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX data_checks_lookup ON monitoring.data_checks (spec, check_name, as_of DESC);

CREATE TABLE monitoring.alerts (
  rule        text        NOT NULL,
  key         text        NOT NULL,
  state       text        NOT NULL CHECK (state IN ('open', 'resolved')),
  first_seen  timestamptz NOT NULL,
  last_seen   timestamptz NOT NULL,
  resolved_at timestamptz,
  details     jsonb       NOT NULL DEFAULT '{}'::jsonb,
  CHECK ((state = 'resolved') = (resolved_at IS NOT NULL))
);
-- One open alert per (rule, key); resolved alerts are history and may repeat.
CREATE UNIQUE INDEX alerts_one_open ON monitoring.alerts (rule, key) WHERE state = 'open';

-- The decay-retrain ledger (monitoring schema: monitor_role is its only writer, so no grants
-- on core are needed). One row per (spec, rule, last evaluated origin) a rule fired for.
--   triggered         the [backtest, train] chain exists (chain_id); promotion not decided yet
--   superseded        another rule won, or a retrain of the spec was in flight (reason); a later
--                     cycle that finds the spec free turns it into 'triggered'
--   promoted          the version is champion (promotion_audit_id when the monitor promoted it)
--   gate_failed       the full gate said no; the version stays a challenger for a human
--   skipped_disabled  auto-promotion was not permitted when the train finished (flag off, or
--                     the spec's current rule is not 'promotion: auto'); never promoted later
--   error             a transient failure; retried with backoff until attempts reaches the cap
CREATE TABLE monitoring.retrains (
  spec               text        NOT NULL,
  rule               text        NOT NULL,
  last_origin        timestamptz NOT NULL,
  chain_id           uuid,
  strategy           text        NOT NULL,
  state              text        NOT NULL CHECK (state IN
    ('triggered', 'superseded', 'promoted', 'gate_failed', 'skipped_disabled', 'error')),
  attempts           int         NOT NULL DEFAULT 0,
  last_error         text,
  reason             text,
  promotion_audit_id uuid,
  created_at         timestamptz NOT NULL DEFAULT now(),
  updated_at         timestamptz NOT NULL DEFAULT now(),
  UNIQUE (spec, rule, last_origin)
);

-- Consecutive breaching cycles of a rule's key, for rules with ``for`` > 1 (so a restart does
-- not reset the count). A row is deleted once the key stops breaching or its rule is removed.
CREATE TABLE monitoring.streaks (
  rule       text        NOT NULL,
  key        text        NOT NULL,
  breaches   int         NOT NULL CHECK (breaches > 0),
  updated_at timestamptz NOT NULL,
  PRIMARY KEY (rule, key)
);

CREATE TABLE monitoring.heartbeats (
  component text PRIMARY KEY,
  at        timestamptz NOT NULL,
  details   jsonb       NOT NULL DEFAULT '{}'::jsonb
);

-- Accuracy by (spec, model_version, h) and by (spec, model_version, origin). Where a cell was
-- scored more than once, only its latest as_of counts. bias = mean(yhat - y) (positive means
-- over-forecast); wape = sum(abs_err) / sum(|y|) (NULL when sum|y| = 0); mae = mean(abs_err).
CREATE VIEW monitoring.accuracy_summary AS
WITH latest AS (
  SELECT DISTINCT ON (spec, origin, model_version, series_id, ds)
         spec, origin, model_version, h, y, yhat, abs_err
    FROM monitoring.accuracy
   ORDER BY spec, origin, model_version, series_id, ds, as_of DESC
), agg AS (
  SELECT spec, model_version, h, origin,
         count(*)                           AS n,
         sum(abs_err)                       AS sum_abs_err,
         sum(abs(y))                        AS sum_abs_y,
         sum(yhat - y)                      AS sum_err
    FROM latest
   GROUP BY GROUPING SETS ((spec, model_version, h), (spec, model_version, origin))
)
SELECT spec, model_version,
       CASE WHEN h IS NOT NULL THEN 'h' ELSE 'origin' END AS grain,
       h, origin, n,
       sum_abs_err / NULLIF(sum_abs_y, 0) AS wape,
       sum_abs_err / n                    AS mae,
       sum_err / n                        AS bias
  FROM agg;

GRANT USAGE ON SCHEMA monitoring TO monitor_role, api_role, console_role;
GRANT SELECT, INSERT ON monitoring.accuracy, monitoring.origin_skill, monitoring.data_checks
  TO monitor_role;
GRANT SELECT, INSERT, UPDATE ON monitoring.alerts, monitoring.heartbeats, monitoring.retrains
  TO monitor_role;
GRANT SELECT, INSERT, UPDATE, DELETE ON monitoring.streaks TO monitor_role;
GRANT USAGE ON SEQUENCE monitoring.data_checks_id_seq TO monitor_role;
GRANT SELECT ON monitoring.accuracy_summary TO monitor_role;
GRANT SELECT ON ALL TABLES IN SCHEMA monitoring TO api_role, console_role;

GRANT USAGE ON SCHEMA core, forecast TO monitor_role;
GRANT SELECT ON forecast.forecasts, forecast.published TO monitor_role;
GRANT SELECT ON core.jobs, core.runs, core.chains, core.spec_versions, core.specs,
  core.calendars TO monitor_role;
