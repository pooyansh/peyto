# Console

A small read-only web console for watching the platform work. It never writes: it connects as
`console_role` (migration `050_console.sql`), which has `SELECT` on `core.chains`, `core.jobs`,
`core.runs`, `core.promotions`, `forecast.published`, `forecast.forecasts` and the tables and
views of the `monitoring` schema (migration `080_monitoring.sql`), and nothing else.
Each request also opens its connection with `default_transaction_read_only=on` and a 5 s
statement timeout.

## Pages

| Path | Shows |
| --- | --- |
| `/` | Queue depth per queue and state, oldest pending age, deferred jobs, live leases, latest chains |
| `/chains`, `/chains/{id}` | Chains (filter with `?spec=`) and one chain's steps and attempts |
| `/runs` | Per-attempt runs with `as_of`, outcome and duration (`?job=<id>` to filter) |
| `/publishing`, `/publishing/{spec}/{origin}` | Publishing ledger and a few forecast rows for one spec and origin |
| `/models` | Champion and previous champion per model, plus promotion history |
| `/accuracy` | Scored accuracy per spec, by horizon and for the newest origins (`?spec=`, `?limit=`) with cells scored, WAPE, MAE and bias per model version |
| `/time` | Time-grid preview: origin, targets and run times. Works without a database |
| `/healthz` | JSON: `{"status": "ok", "database": "up" \| "unconfigured"}`, or 503 when the database is down |

Live pages reload every 5 s; add `?refresh=0` (or use the pause link) to stop. Champions are
replayed from completed promotion rows; the model registry is the source of truth.
The accuracy page reads the same query as the API's `GET /v1/monitoring/{spec}/accuracy`
(`peyto.monitor.queries.accuracy_rows`), so the two always agree. Where a cell was scored more
than once, its latest score counts, and bias is the mean of forecast minus actual, so a positive
value means over-forecasting. The page is empty until the monitor has scored forecasts.
A lease is shown as expiring 120 s after its last heartbeat (`DEFAULT_LEASE_SECONDS` in the
queue client); a negative value means the next claim will reap it.

When no DSN is given, or Postgres is unreachable, pages show a banner instead of failing.

## Run

```
uv sync --extra console
uv run peyto-console --dsn postgresql://console_role@localhost:5432/forecast_app
```

Defaults: `127.0.0.1:8002`. Options: `--host`, `--port`, `--dsn`; environment: `PEYTO_CONSOLE_DSN`,
`PEYTO_CONSOLE_HOST`, `PEYTO_CONSOLE_PORT`. The console has no authentication; keep it on
localhost or behind your own access proxy. In the compose stack the `console` service listens
on port 8002 and connects as `console_role`.

The console is optional: `import peyto` never imports it, and the extra adds `fastapi`,
`uvicorn`, `jinja2` and `psycopg`.
