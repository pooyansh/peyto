-- serve_role: the online serving process. 001/030 already gave it USAGE on forecast, SELECT on
-- the published forecasts and INSERT on forecast.online_requests; this file adds what serve still
-- needs: it authenticates callers with the API's keys and loads the served specs and their
-- calendars, so it reads core.api_keys, core.specs, core.spec_versions and core.calendars.
-- It writes nothing but the request log: no UPDATE/DELETE anywhere, no SELECT on the log.
GRANT USAGE ON SCHEMA core TO serve_role;
GRANT SELECT ON core.api_keys, core.specs, core.spec_versions, core.calendars TO serve_role;
