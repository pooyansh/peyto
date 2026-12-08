-- I-27: cron retrains join the decay-retrain ledger so the monitor's safe auto-promotion applies
-- to them unchanged (flag, current rule still says auto, full gate, retries, system:auto audit).
-- ``trigger`` says what fired the retrain. A cron retrain chain is recorded by POST /v1/chains in
-- the transaction that creates the chain, so api_role may INSERT (only) into the ledger; the
-- monitor remains the only role that updates it. For a cron retrain ``last_origin`` is the
-- scheduled instant the chain was fired for, so each fire is its own row.
ALTER TABLE monitoring.retrains
  ADD COLUMN trigger text NOT NULL DEFAULT 'decay' CHECK (trigger IN ('decay', 'cron'));

GRANT INSERT ON monitoring.retrains TO api_role;
