-- The target time of an online forecast request (POST /v1/online/forecast with "target"), kept
-- apart from the stored response, which stays exactly as it was sent. NULL when the request had no
-- target. forecast.online_requests is owned by forecast_publisher; serve_role keeps its table-level
-- INSERT (030), which covers the new column, and still has no SELECT, UPDATE or DELETE.
ALTER TABLE forecast.online_requests ADD COLUMN IF NOT EXISTS target timestamptz;
