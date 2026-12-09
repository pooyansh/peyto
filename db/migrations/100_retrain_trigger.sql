-- I-27: cron retrains join the decay-retrain ledger so the monitor's safe auto-promotion applies
-- to them unchanged (flag, current rule still says auto, full gate, retries, system:auto audit).
-- ``trigger`` says what fired the retrain. For a cron retrain ``last_origin`` is the scheduled
-- instant the chain was fired for, so each fire is its own row.
ALTER TABLE monitoring.retrains
  ADD COLUMN trigger text NOT NULL DEFAULT 'decay' CHECK (trigger IN ('decay', 'cron'));

-- api_role never writes the ledger directly (a plain INSERT could name any chain, state or
-- trigger). POST /v1/chains calls these two functions instead; they are owned by monitor_role,
-- the role that owns the ledger, and write only cron rows:
--   record_cron_retrain    state 'triggered', and only for a chain whose idempotency key is
--                          'retrain:<spec>:cron:<rule>:...' (the chain is a cron retrain of that very rule)
--   record_cron_superseded state 'superseded' with reason 'in_flight' (RET-5), no chain
CREATE FUNCTION monitoring.record_cron_retrain(p_spec text, p_rule text, p_last_origin timestamptz,
                                               p_chain uuid, p_strategy text) RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE n int;
BEGIN
  IF NOT EXISTS (SELECT 1 FROM core.chains
                  WHERE id = p_chain AND spec_name = p_spec
                    AND starts_with(idempotency_key,
                                    'retrain:' || p_spec || ':cron:' || p_rule || ':')) THEN
    RAISE EXCEPTION 'chain % is not a cron retrain chain of spec % and rule %',
      p_chain, p_spec, p_rule
      USING ERRCODE = 'check_violation';
  END IF;
  INSERT INTO monitoring.retrains (spec, rule, last_origin, chain_id, strategy, state, trigger)
  VALUES (p_spec, p_rule, p_last_origin, p_chain, p_strategy, 'triggered', 'cron')
  ON CONFLICT (spec, rule, last_origin) DO NOTHING;
  GET DIAGNOSTICS n = ROW_COUNT;
  RETURN n > 0;
END $$;

CREATE FUNCTION monitoring.record_cron_superseded(p_spec text, p_rule text,
                                                  p_last_origin timestamptz, p_strategy text)
RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE n int;
BEGIN
  INSERT INTO monitoring.retrains (spec, rule, last_origin, strategy, state, reason, trigger)
  VALUES (p_spec, p_rule, p_last_origin, p_strategy, 'superseded', 'in_flight', 'cron')
  ON CONFLICT (spec, rule, last_origin) DO NOTHING;
  GET DIAGNOSTICS n = ROW_COUNT;
  RETURN n > 0;
END $$;

-- A new owner needs CREATE on the schema while the owner changes; it is taken back right after.
GRANT CREATE ON SCHEMA monitoring TO monitor_role;
ALTER FUNCTION monitoring.record_cron_retrain(text, text, timestamptz, uuid, text)
  OWNER TO monitor_role;
ALTER FUNCTION monitoring.record_cron_superseded(text, text, timestamptz, text)
  OWNER TO monitor_role;
REVOKE CREATE ON SCHEMA monitoring FROM monitor_role;
REVOKE ALL ON FUNCTION monitoring.record_cron_retrain(text, text, timestamptz, uuid, text)
  FROM PUBLIC;
REVOKE ALL ON FUNCTION monitoring.record_cron_superseded(text, text, timestamptz, text)
  FROM PUBLIC;
GRANT EXECUTE ON FUNCTION monitoring.record_cron_retrain(text, text, timestamptz, uuid, text)
  TO api_role;
GRANT EXECUTE ON FUNCTION monitoring.record_cron_superseded(text, text, timestamptz, text)
  TO api_role;
