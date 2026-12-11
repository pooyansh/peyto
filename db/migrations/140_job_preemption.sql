-- Preemption: a worker that is stopping (deploy, scale-in) hands its running job back at once
-- instead of letting the lease expire. The attempt does not count toward max attempts, the same way
-- a deferral doesn't: deferrals is bumped, so reap_jobs/claim_job's budget check
-- (attempts - attempt_base - deferrals < max) stays correct. A separate cap stops a job from
-- bouncing forever.
ALTER TABLE core.jobs ADD COLUMN IF NOT EXISTS preemptions int NOT NULL DEFAULT 0;
ALTER TABLE core.runs ADD COLUMN IF NOT EXISTS preempted boolean NOT NULL DEFAULT false;
ALTER TABLE core.runs DROP CONSTRAINT IF EXISTS runs_outcome_check;
ALTER TABLE core.runs ADD CONSTRAINT runs_outcome_check
  CHECK (outcome IN ('SUCCEEDED','FAILED','CANCELLED','deferred','lease_expired','preempted'));

-- Fenced release, same fence as finish_job: (id, worker, attempt) and state = 'RUNNING'.
-- Returns 'released' (back to PENDING, attempt not spent), 'failed' (preempted p_max_preemptions
-- times already: FAILED, dependents propagate as usual) or 'lease_lost' (the fence does not match).
CREATE OR REPLACE FUNCTION core.release_job(p_id uuid, p_worker text, p_attempt int, p_reason text,
                                            p_max_preemptions int DEFAULT 10) RETURNS text
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE n int;
BEGIN
  SELECT j.preemptions INTO n FROM core.jobs j
   WHERE j.id = p_id AND j.state = 'RUNNING' AND j.worker_id = p_worker AND j.attempts = p_attempt
   FOR UPDATE;
  IF NOT FOUND THEN RETURN 'lease_lost'; END IF;
  -- A released official predict leaves its staging table behind otherwise (the next attempt has a
  -- different table name). The job is still ours here, so discard_staging's fence accepts it.
  PERFORM core.discard_staging(p_id, p_worker, p_attempt);
  IF n >= p_max_preemptions THEN
    PERFORM core.finish_job(p_id, 'FAILED', 'preempted too many times', p_worker, p_attempt);
    RETURN 'failed';
  END IF;
  UPDATE core.jobs SET state = 'PENDING', worker_id = NULL, started_at = NULL, heartbeat_at = NULL,
         preemptions = preemptions + 1, deferrals = deferrals + 1, error = p_reason
   WHERE id = p_id;
  UPDATE core.runs SET outcome = 'preempted', preempted = true, finished_at = now()
   WHERE job_id = p_id AND attempt = p_attempt;
  RETURN 'released';
END $$;

ALTER FUNCTION core.release_job(uuid, text, int, text, int) OWNER TO queue_owner;
REVOKE ALL ON FUNCTION core.release_job(uuid, text, int, text, int) FROM PUBLIC;
-- release_job runs as queue_owner and drops the staging table through the publisher's function.
GRANT EXECUTE ON FUNCTION core.discard_staging(uuid, text, int) TO queue_owner;
GRANT EXECUTE ON FUNCTION core.release_job(uuid, text, int, text, int) TO exp_role, inf_role, monitor_role;
