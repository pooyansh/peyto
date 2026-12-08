-- target_recent keeps the period key of every value. Without it a reader had to assume the
-- values are consecutive grid periods ending at window_end, and one period missing offline
-- shifted all older values by one. ds_window[i] is the target_ts key of y_window[i].
-- Rows written before this migration have no ds_window (NULL): readers treat them as not
-- usable. A rebuild at the same as_of repairs such a row in place (the one UPDATE the workers
-- may do, see the column grant below), so a retried job fixes rows written before this column.
ALTER TABLE features.target_recent ADD COLUMN IF NOT EXISTS ds_window text[];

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
    INSERT INTO features.target_recent AS t (entity_id, y_window, ds_window, window_end, event_timestamp)
    SELECT entity_id,
           array_agg(y ORDER BY target_ts::timestamptz),
           array_agg(target_ts ORDER BY target_ts::timestamptz),
           (array_agg(target_ts ORDER BY target_ts::timestamptz DESC))[1],
           $1
    FROM ranked
    WHERE rn <= $2
    GROUP BY entity_id
    ON CONFLICT (entity_id, event_timestamp) DO UPDATE
      SET y_window = EXCLUDED.y_window,
          ds_window = EXCLUDED.ds_window,
          window_end = EXCLUDED.window_end
      WHERE t.ds_window IS NULL
  $q$, dataset) USING as_of, window_len, since;
  GET DIAGNOSTICS inserted = ROW_COUNT;
  RETURN inserted;
END $$;

-- Only the three content columns, only through the rebuild's ON CONFLICT (rows without
-- ds_window); there is still no table-wide UPDATE and no DELETE.
GRANT UPDATE (y_window, ds_window, window_end) ON features.target_recent TO feast_worker;
