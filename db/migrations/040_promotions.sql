-- Promotion audit trail (database: forecast_app, schema: core), owned by queue_owner.
-- The registry alias write is not part of this transaction: the API inserts a PENDING row,
-- commits, moves the alias, then marks the row DONE. On startup PENDING rows are reconciled
-- against the registry's actual @champion.
CREATE TABLE IF NOT EXISTS core.promotions (
  id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  model_name   text NOT NULL,
  from_version int,                                -- NULL for the first champion
  to_version   int NOT NULL CHECK (to_version > 0),
  kind         text NOT NULL CHECK (kind IN ('promote','rollback')),
  actor        text NOT NULL,
  reason       text NOT NULL DEFAULT '',
  gate         jsonb,                              -- GateResult.to_dict(); NULL for rollbacks
  state        text NOT NULL DEFAULT 'PENDING' CHECK (state IN ('PENDING','DONE','FAILED')),
  created_at   timestamptz NOT NULL DEFAULT now(),
  finished_at  timestamptz
);
ALTER TABLE core.promotions OWNER TO queue_owner;
CREATE INDEX IF NOT EXISTS promotions_model_ix ON core.promotions (model_name, created_at);

GRANT USAGE ON SCHEMA core TO api_role, monitor_role;
GRANT SELECT, INSERT, UPDATE ON core.promotions TO api_role;
GRANT SELECT ON core.promotions TO monitor_role;
