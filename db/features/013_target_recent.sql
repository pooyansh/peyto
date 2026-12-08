-- Online history view: one row per entity holding the last L target values as an array, so an
-- online read gets a whole window with one keyed lookup. Append-only like target_values: a
-- rebuild adds rows stamped event_timestamp = as_of, never an UPDATE, and Feast serves the
-- newest one per entity.
CREATE TABLE IF NOT EXISTS features.target_recent (
  entity_id       text               NOT NULL,
  y_window        double precision[] NOT NULL,  -- oldest to newest; NaN is a valid element
  window_end      text               NOT NULL,  -- ISO-8601 UTC key of the newest period
  event_timestamp timestamptz        NOT NULL,  -- the rebuild's as_of
  created         timestamptz        NOT NULL DEFAULT now(),
  PRIMARY KEY (entity_id, event_timestamp)
);

-- Append one row per entity of `dataset`: the last `window_len` values known at `as_of`.
--
-- `dataset` names the offline table in schema `features` (the Feast view's table), today
-- `target_values` (issue I-17: one view per dataset). Point-in-time: for each
-- (entity_id, target_ts) the row with the latest event_timestamp <= as_of; the window is cut
-- at the entity's newest target_ts. Values are ordered by target_ts as a timestamp. A repeat
-- call with the same as_of keeps the rows already there. Returns the rows inserted.
--
-- `since` (optional) bounds the scan: observations of periods before it are not read, so a
-- rebuild costs the recent periods, not the whole history. The caller derives it from the grid
-- (the start of the period L + a few periods before as_of). An entity whose newest period is
-- older than `since` gets no row, which a reader treats as unknown (stale) anyway.
CREATE OR REPLACE FUNCTION features.rebuild_target_recent(
  dataset text, window_len int, as_of timestamptz, since timestamptz DEFAULT NULL
) RETURNS bigint
LANGUAGE plpgsql AS $$
DECLARE inserted bigint;
BEGIN
  IF window_len < 1 THEN
    RAISE EXCEPTION 'window_len must be >= 1, got %', window_len;
  END IF;
  EXECUTE format($q$
    WITH latest AS (
      SELECT DISTINCT ON (entity_id, target_ts) entity_id, target_ts, y
      FROM features.%I
      WHERE event_timestamp <= $1
        AND ($3::timestamptz IS NULL OR target_ts::timestamptz >= $3)
      ORDER BY entity_id, target_ts, event_timestamp DESC
    ), ranked AS (
      SELECT entity_id, target_ts, y,
             row_number() OVER (PARTITION BY entity_id
                                ORDER BY target_ts::timestamptz DESC) AS rn
      FROM latest
    )
    INSERT INTO features.target_recent (entity_id, y_window, window_end, event_timestamp)
    SELECT entity_id,
           array_agg(y ORDER BY target_ts::timestamptz),
           (array_agg(target_ts ORDER BY target_ts::timestamptz DESC))[1],
           $1
    FROM ranked
    WHERE rn <= $2
    GROUP BY entity_id
    ON CONFLICT (entity_id, event_timestamp) DO NOTHING
  $q$, dataset) USING as_of, window_len, since;
  GET DIAGNOSTICS inserted = ROW_COUNT;
  RETURN inserted;
END $$;

GRANT ALL ON features.target_recent TO feast;
GRANT SELECT ON features.target_recent TO feature_reader, feature_loader;
-- Workers read it (materialize) and append to it (rebuild); they never change or delete rows.
GRANT SELECT, INSERT ON features.target_recent TO feast_worker;
