-- serve_role: the online serving process. Grants only what was still missing after 001/030:
-- 030 gave it USAGE on forecast, SELECT on the published forecasts and INSERT on
-- forecast.online_requests (re-stated here so the role's whole surface reads in one file).
-- Serve authenticates callers with the API's keys and loads the served specs and their
-- calendars, so it reads core.api_keys, core.specs, core.spec_versions and core.calendars.
-- It writes nothing but the request log: no UPDATE/DELETE anywhere, no SELECT on the log.
GRANT USAGE ON SCHEMA core TO serve_role;
GRANT SELECT ON core.api_keys, core.specs, core.spec_versions, core.calendars TO serve_role;
GRANT USAGE ON SCHEMA forecast TO serve_role;
GRANT SELECT ON forecast.forecasts, forecast.published TO serve_role;
GRANT INSERT ON forecast.online_requests TO serve_role;
