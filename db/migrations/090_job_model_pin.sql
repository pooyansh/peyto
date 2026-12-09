-- Pin the model version of an official predict at run time (I-25).
-- A chain's predict step is created without a version; the worker resolves @champion when it
-- claims the job and records the result here, so the publish ledger (core.publish_forecast reads
-- core.jobs.model_version) names the version that produced the rows.
-- Fenced like every worker write: only the worker holding the RUNNING official predict at that
-- attempt may set it, and only while it is unset or already equal (never re-pins a different
-- version). Returns false when the fence refuses.
CREATE OR REPLACE FUNCTION core.pin_job_model_version(p_job uuid, p_worker text, p_attempt int,
                                                      p_version int) RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, core AS $$
DECLARE n int;
BEGIN
  UPDATE core.jobs SET model_version = p_version
   WHERE id = p_job AND state = 'RUNNING' AND worker_id = p_worker AND attempts = p_attempt
     AND kind = 'predict' AND purpose = 'official'
     AND (model_version IS NULL OR model_version = p_version);
  GET DIAGNOSTICS n = ROW_COUNT;
  RETURN n > 0;
END $$;

ALTER FUNCTION core.pin_job_model_version(uuid, text, int, int) OWNER TO queue_owner;
REVOKE ALL ON FUNCTION core.pin_job_model_version(uuid, text, int, int) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION core.pin_job_model_version(uuid, text, int, int) TO inf_role;
