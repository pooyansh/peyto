-- Every state change a worker can make goes through these SECURITY DEFINER functions (owner
-- queue_owner). Workers have SELECT on core.jobs and EXECUTE here, but no UPDATE: a bug can't bypass
-- the fence by writing state or worker_id directly.

-- Fenced finish. Only the current lease holder (same worker_id AND attempts) can finish.
-- On FAILED/CANCELLED every transitive PENDING dependent becomes UPSTREAM_FAILED. false = lease lost.
CREATE OR REPLACE FUNCTION core.finish_job(p_id uuid, p_state text, p_error text,
                                           p_worker text, p_attempt int) RETURNS boolean
LANGUAGE sql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
  WITH RECURSIVE done AS (
    UPDATE core.jobs SET state = p_state, error = p_error, finished_at = now()
     WHERE id = p_id AND state = 'RUNNING' AND worker_id = p_worker AND attempts = p_attempt
       AND p_state IN ('SUCCEEDED', 'FAILED', 'CANCELLED')
    RETURNING id, state
  ), downstream(id) AS (
    SELECT j.id FROM core.jobs j, done
     WHERE done.state IN ('FAILED','CANCELLED') AND done.id = ANY (j.depends_on)
    UNION
    SELECT j.id FROM core.jobs j JOIN downstream d ON d.id = ANY (j.depends_on)
  ), propagated AS (
    UPDATE core.jobs SET state = 'UPSTREAM_FAILED', finished_at = now(),
           error = 'upstream job failed: ' || p_id::text
     WHERE id IN (SELECT id FROM downstream) AND state = 'PENDING'
    RETURNING id
  ), run AS (
    UPDATE core.runs r SET outcome = done.state, finished_at = now()
      FROM done WHERE r.job_id = done.id AND r.attempt = p_attempt
    RETURNING r.id
  )
  SELECT EXISTS (SELECT 1 FROM done);
$$;

-- Defer (fenced): give the job back with a backoff, e.g. history not yet built for origin. The
-- attempt doesn't count toward max attempts. Refused after p_deadline: the caller then finishes the
-- job FAILED. The next claim gets a fresh as_of, so it reads whatever has been loaded since.
CREATE OR REPLACE FUNCTION core.defer_job(p_id uuid, p_worker text, p_attempt int,
                                          p_delay_seconds int, p_reason text, p_deadline timestamptz)
RETURNS boolean
LANGUAGE sql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
  -- The backoff is clamped to the deadline (a 06:57 defer with 300 s and a 07:00 deadline retries
  -- at 07:00). Refused when the deadline has passed, or when as_of is pinned (a rerun or a default
  -- backfill re-reads the same data, so waiting cannot heal it): the caller then fails the job.
  WITH d AS (
    UPDATE core.jobs SET state = 'PENDING', worker_id = NULL, started_at = NULL, heartbeat_at = NULL,
           not_before = least(now() + make_interval(secs => p_delay_seconds), p_deadline),
           deferrals = deferrals + 1, error = p_reason
     WHERE id = p_id AND state = 'RUNNING' AND worker_id = p_worker AND attempts = p_attempt
       AND NOT pin_as_of AND now() < p_deadline
    RETURNING id
  ), run AS (
    UPDATE core.runs r SET outcome = 'deferred', finished_at = now()
      FROM d WHERE r.job_id = d.id AND r.attempt = p_attempt
    RETURNING r.id
  )
  SELECT EXISTS (SELECT 1 FROM d);
$$;

-- Cancel a PENDING job (API). Its dependents become UPSTREAM_FAILED.
CREATE OR REPLACE FUNCTION core.cancel_job(p_id uuid) RETURNS boolean
LANGUAGE sql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
  WITH RECURSIVE done AS (
    UPDATE core.jobs SET state = 'CANCELLED', error = 'cancelled', finished_at = now()
     WHERE id = p_id AND state = 'PENDING'
    RETURNING id
  ), downstream(id) AS (
    SELECT j.id FROM core.jobs j, done WHERE done.id = ANY (j.depends_on)
    UNION
    SELECT j.id FROM core.jobs j JOIN downstream d ON d.id = ANY (j.depends_on)
  ), propagated AS (
    UPDATE core.jobs SET state = 'UPSTREAM_FAILED', finished_at = now(),
           error = 'upstream job cancelled: ' || p_id::text
     WHERE id IN (SELECT id FROM downstream) AND state = 'PENDING'
    RETURNING id
  )
  SELECT EXISTS (SELECT 1 FROM done);
$$;

-- Fenced heartbeat. false = lease lost: the worker must stop and must not publish.
CREATE OR REPLACE FUNCTION core.heartbeat_job(p_id uuid, p_worker text, p_attempt int) RETURNS boolean
LANGUAGE sql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
  WITH hb AS (
    UPDATE core.jobs SET heartbeat_at = now()
     WHERE id = p_id AND state = 'RUNNING' AND worker_id = p_worker AND attempts = p_attempt
    RETURNING id)
  SELECT EXISTS (SELECT 1 FROM hb);
$$;

-- Lease expiry across all queues: requeue jobs with attempts left, fail (and propagate) the rest.
CREATE OR REPLACE FUNCTION core.reap_jobs(p_lease_seconds int DEFAULT 120, p_max_attempts int DEFAULT 3)
RETURNS TABLE (job_id uuid, action text)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE r record;
BEGIN
  FOR r IN SELECT j.id, j.worker_id, j.attempts, j.deferrals, j.attempt_base FROM core.jobs j
            WHERE j.state = 'RUNNING' AND j.heartbeat_at < now() - make_interval(secs => p_lease_seconds)
            FOR UPDATE SKIP LOCKED
  LOOP
    IF r.attempts - r.attempt_base - r.deferrals < p_max_attempts THEN
      UPDATE core.jobs j SET state = 'PENDING', worker_id = NULL, started_at = NULL,
             heartbeat_at = NULL, error = 'lease expired' WHERE j.id = r.id;
      UPDATE core.runs x SET outcome = 'lease_expired', finished_at = now()
       WHERE x.job_id = r.id AND x.attempt = r.attempts;
      job_id := r.id; action := 'requeued';
    ELSE
      PERFORM core.finish_job(r.id, 'FAILED', 'lease expired; out of attempts', r.worker_id, r.attempts);
      job_id := r.id; action := 'exhausted';
    END IF;
    RETURN NEXT;
  END LOOP;
END $$;

-- Claim: reap first (no consumer can skip it), then take the next runnable job on this queue:
-- PENDING, not deferred, image matches, every dependency SUCCEEDED. Fixes this attempt's as_of
-- (now(), unless pinned for a rerun) and records the attempt in core.runs.
CREATE OR REPLACE FUNCTION core.claim_job(p_worker text, p_queue text, p_image text DEFAULT NULL,
                                          p_lease_seconds int DEFAULT 120, p_max_attempts int DEFAULT 3)
RETURNS SETOF core.jobs
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE j core.jobs;
BEGIN
  PERFORM core.reap_jobs(p_lease_seconds, p_max_attempts);
  UPDATE core.jobs x
     SET state = 'RUNNING', worker_id = p_worker, attempts = x.attempts + 1,
         started_at = now(), heartbeat_at = now(), not_before = NULL,
         as_of = CASE WHEN x.pin_as_of THEN x.as_of ELSE now() END
   WHERE x.id = (
     SELECT c.id FROM core.jobs c
      WHERE c.queue = p_queue AND c.state = 'PENDING'
        AND (c.not_before IS NULL OR c.not_before <= now())
        AND (c.image_tag IS NULL OR c.image_tag = p_image)
        AND NOT EXISTS (SELECT 1 FROM core.jobs d
                         WHERE d.id = ANY (c.depends_on) AND d.state <> 'SUCCEEDED')
      ORDER BY c.priority, c.created_at
      FOR UPDATE SKIP LOCKED
      LIMIT 1)
  RETURNING x.* INTO j;
  IF j.id IS NULL THEN RETURN; END IF;
  INSERT INTO core.runs (job_id, attempt, worker_id, as_of) VALUES (j.id, j.attempts, p_worker, j.as_of);
  RETURN NEXT j;
END $$;

ALTER FUNCTION core.finish_job(uuid, text, text, text, int)   OWNER TO queue_owner;
ALTER FUNCTION core.cancel_job(uuid)                          OWNER TO queue_owner;
ALTER FUNCTION core.defer_job(uuid, text, int, int, text, timestamptz) OWNER TO queue_owner;
ALTER FUNCTION core.heartbeat_job(uuid, text, int)            OWNER TO queue_owner;
ALTER FUNCTION core.reap_jobs(int, int)                       OWNER TO queue_owner;
ALTER FUNCTION core.claim_job(text, text, text, int, int)     OWNER TO queue_owner;
REVOKE ALL ON FUNCTION core.finish_job(uuid, text, text, text, int), core.cancel_job(uuid),
  core.heartbeat_job(uuid, text, int), core.reap_jobs(int, int),
  core.claim_job(text, text, text, int, int), core.defer_job(uuid, text, int, int, text, timestamptz)
  FROM PUBLIC;

GRANT USAGE ON SCHEMA core TO api_role, exp_role, inf_role, monitor_role, forecast_publisher;
-- control plane: creates chains and jobs (incl. resetting failed steps on resend)
GRANT SELECT, INSERT, UPDATE ON core.chains, core.jobs TO api_role;
GRANT EXECUTE ON FUNCTION core.cancel_job(uuid) TO api_role;
-- consumers: read-only on the table, all changes through the fenced functions
GRANT SELECT ON core.jobs, core.chains, core.runs TO exp_role, inf_role, monitor_role;
GRANT SELECT ON core.runs TO api_role;
GRANT EXECUTE ON FUNCTION core.claim_job(text, text, text, int, int), core.heartbeat_job(uuid, text, int),
  core.reap_jobs(int, int), core.finish_job(uuid, text, text, text, int),
  core.defer_job(uuid, text, int, int, text, timestamptz)
  TO exp_role, inf_role, monitor_role;
-- M3 (030_publish.sql): the publish function finishes jobs and row-locks them
-- (FOR UPDATE needs UPDATE on a column). These grants move there with the publishing block:
--   GRANT SELECT, UPDATE (heartbeat_at) ON core.jobs TO forecast_publisher;
--   GRANT EXECUTE ON FUNCTION core.finish_job(uuid, text, text, text, int) TO forecast_publisher;
