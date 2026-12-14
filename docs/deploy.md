# Deploying the stack

## Overview

The same image and the same services run in two shapes.

- **The local dev stack** (`compose.yaml`) is for development and tests. Logins are trusted
  without a password, every service publishes a port on `127.0.0.1`, and nothing is encrypted.
- **The cloud rehearsal** (`compose.cloud.yaml`, used on top of the base file) rehearses the
  production shape on one machine. Every login has a password, Postgres only speaks TLS, no
  secret is an environment value, the networks are private, Caddy is the only way in, and the
  console and MLflow need a single sign-on login. The API and serve stay on API keys.

The sections follow that order: the dev stack and its services, what the overlay adds, secrets,
database roles and TLS, API keys, the front door, single sign-on, artifacts, loading data, the
checks that prove it all (a live check and a smoke test of the overlay), notes for production and
troubleshooting. Deploying to AWS has its own runbook, [deploy-aws.md](deploy-aws.md). The design is
in [forecast_platform_v0.html](forecast_platform_v0.html) (Components, Deployment) and the decisions behind it in [decisions.md](decisions.md).

## Local dev stack

`docker compose up --build` starts: `postgres` (platform, databases `forecast_app` and
`mlflow`), `feast-db` (feature store, own server and volume), a one-shot `migrate`, a one-shot
`feast-apply`, `mlflow`,
`api` (:8000), `worker-exp`, `worker-inf`, `monitor` and `console` (:8002), and the lineage backend
`marquez` (API on host :5002) with its own Postgres `marquez-db` (see Lineage). `serve` (:8001) is
optional and starts only with `--profile serve` (see Online serving); the Marquez UI `marquez-web`
(:3000) only with `--profile lineage-ui`. One image serves every peyto service; only the command
differs.

Every port that `compose.yaml` publishes is bound to the loopback address
(`127.0.0.1:8002:8002` and so on), because the console, MLflow, Marquez and Prefect have no login
and the api and serve are meant to sit behind a proxy. Nothing in the plain stack is reachable
from the network. To reach it from another machine, put the cloud overlay's Caddy in front (see
Cloud rehearsal) or change a mapping yourself and accept that the service is then open.

`mlflow` is built from `deploy/mlflow/Dockerfile` (the pinned `mlflow` server plus `psycopg2-binary`
and `boto3`), so nothing is installed when the container starts, in either stack. Keep its
`MLFLOW_VERSION` equal to the version in `uv.lock`. The image runs as uid 10001 and its base is pinned by digest. A dev `mlartifacts` volume created by an older, root-run image stays root-owned: remove it or `chown 10001` it once. `api`, `serve`, `console` and `mlflow` have health checks (`/healthz`;
MLflow's `/health`) that use the image's own Python, and the services that need MLflow or the API
wait for them to be healthy. `serve` restarts at most five times on failure, so a missing
`PEYTO_SERVE_SPECS` does not loop forever. Nothing in the peyto apps checks the `Host` header; only
MLflow does (`--allowed-hosts`, which includes `peyto.localhost` for the reverse proxy).

Worker work directories (`PEYTO_WORKDIR`) are scratch space only: handlers write nothing outside
that directory and the model registry, so a worker container can be recreated at any time.

### Migrations

`peyto-migrate [--dsn DSN] --dir migrations|features|PATH` applies `*.sql` in sorted order, one
transaction per file, and records name and sha256 in `public.peyto_schema_migrations`. It is
safe to re-run. If an already applied file was edited it exits 3 and applies nothing further:
add a new migration instead. Exit codes: 0 ok, 1 a file failed, 2 bad config, 3 checksum changed.
The `migrate` service uses a superuser DSN for both databases; run it before upgrading services.
Without `--dsn`, `--dir migrations` reads `PEYTO_MIGRATE_APP_DSN` and `--dir features` reads
`PEYTO_MIGRATE_FEATURES_DSN`, after secrets are resolved, so either can be given as `..._DSN_FILE`
or `..._DSN_SECRET`. A `PATH` directory needs `--dsn`.

A migration only adds. A rolling update (the AWS target does one by default) runs the old and the
new code side by side for a while, so a migration may add columns, tables and functions but not
drop or rename what the running version reads. A removal ships in a later release, once no
running version uses the old objects. Run the migration before the services are replaced.

### One DSN per component (STO-3)

| Service | Variable | Login |
|---|---|---|
| api | `PEYTO_API_DSN` | `api_role` |
| worker-exp | `PEYTO_APP_DSN`, `PEYTO_FEATURE_SOURCE`, `FEAST_PG_*` | `exp_role`, `feast_worker` |
| worker-inf | `PEYTO_APP_DSN`, `PEYTO_FEATURE_SOURCE`, `FEAST_PG_*` | `inf_role`, `feast_worker` |
| serve | `PEYTO_SERVE_DSN`, `FEAST_PG_*` | `serve_role`, `feast_serve` |
| monitor | `PEYTO_MONITOR_DSN`, `PEYTO_MONITOR_API_DSN`, `PEYTO_FEATURE_SOURCE`, `FEAST_PG_*` | `monitor_role`, `api_role` (decay retrain only), `feast_worker`, `feast_serve` |
| console | `PEYTO_CONSOLE_DSN` | `console_role` |
| feast-apply | `FEAST_PG_*` | `feast` |
| migrate | `PEYTO_MIGRATE_APP_DSN`, `PEYTO_MIGRATE_FEATURES_DSN` | superuser |

Workers never use `api_role`; the monitor holds it only for decay-triggered retrain. Loading observations needs `feature_loader` on the feature DB.
The API gets no feature-store credentials.

### Feature store (Feast)

`feast-apply` runs `peyto-feast-apply` after `migrate`: it registers the entities, the
`target_values` feature view and the `target_values_v1` feature service in the SQL registry on
`feast-db`. Applying the same objects again changes nothing, so it is safe on every
`docker compose up`; do not call `FeatureStore.teardown()` first, because it leaves version
history behind and the next apply then fails. The workers wait for it to finish.

The workers set `PEYTO_FEATURE_SOURCE=feast` and read the connection from `FEAST_PG_HOST`,
`FEAST_PG_PORT`, `FEAST_PG_DB`, `FEAST_PG_USER`, `FEAST_PG_PW` and `FEAST_PG_SSLMODE` (default
`prefer`). They log in as `feast_worker`, which can read the registry and the offline tables,
write materialized values and registry intervals, and create the temporary entity-frame table in
the `features` schema, but cannot change the schema. `feast-apply` uses the `feast` role, which
owns the registry and online tables. Without `PEYTO_FEATURE_SOURCE` (or with `postgres`) the
workers read `features.observations` through `PEYTO_FEATURES_DSN`. Feast reads need
`target_values` rows (`entity_id`, ISO-8601 UTC `target_ts`, `y`, `event_timestamp` = when the
value became known). The `target_values` view has no TTL, so old values stay readable.

Each materialize run starts `PEYTO_MATERIALIZE_OVERLAP` (a duration such as `30m`, default `1h`)
before the end of the last run and re-upserts the latest value per key. A loader must therefore
set `event_timestamp` no older than its commit time minus that overlap, or the row never reaches
the online store.

### Online serving (serve, :8001)

`peyto-serve` answers `POST /v1/online/forecast` with the registry's `@champion` and the
online store. It needs the same API keys as the API (`X-API-Key`; any role may read, a request
that sets `model_version` needs the `modeler` role). Settings:

| Variable | Meaning |
|---|---|
| `PEYTO_SERVE_DSN` | platform Postgres as `serve_role` (reads keys, specs, calendars and forecasts; inserts `forecast.online_requests`, nothing else) |
| `PEYTO_SERVE_SPECS` | comma-separated spec names to serve, or `*` for every stored spec (required; the compose file passes it through from the environment) |
| `PEYTO_SERVE_PRELOAD` | `spec=version` pairs to keep loaded besides the champion and the previous champion |
| `PEYTO_SERVE_MAX_SERIES` | most series per request, default 100 (413 above it) |
| `PEYTO_SERVE_REFRESH_SECONDS` | how often aliases are re-resolved and specs reloaded, default 60 |
| `FEAST_PG_*` | the online store and registry, logged in as `feast_serve` (SELECT only) |
| `PEYTO_REGISTRY`, `MLFLOW_TRACKING_URI` | the registry, read-only, as for the API and workers |

serve starts after `feast-apply`. It holds at most three versions per spec and swaps them
atomically after a refresh, so a champion promoted while it runs is served within
`PEYTO_SERVE_REFRESH_SECONDS` and no response mixes versions. `GET /readyz` is 200 only when
every served spec has a champion loaded and the online store answers; `GET /healthz` is
liveness. Online answers need a fresh `target_recent`: the `materialize` step rebuilds it every
period, and a request whose history ends before the origin is 409 unless `allow_stale` is set.

#### Forecasting one time with `target`

`POST /v1/online/forecast` takes an optional `target`, a time with a timezone (a time without one
is 422). peyto finds the grid period of the spec that contains it (`start <= target < end`, so a
time exactly at a bar start belongs to that bar) and returns only that period's rows, one per
requested series, from the newest complete origin. The answer has the usual shape plus
`target_period` (`start`, `end`) and `h`, the lag of that period. These two fields are present
only when `target` was sent; without it the answer is unchanged. The rows are chosen by the
period's start time, and a model that does not give exactly one row per requested series there
is a 500. `model_version`, `allow_stale` and `PEYTO_SERVE_MAX_SERIES`
work as before. With `allow_stale` the period is matched against the origin the answer is made
at, not the clock's origin: the answer is flagged `stale: true`, and a time that is already
observed at the clock's origin can still be forecast from the older one, with a larger `h`
than a fresh answer would give. Without `allow_stale` a stale window is 409, as always. The request log keeps the `target`
(in UTC) in its own column, `forecast.online_requests.target` (migration 141), and the stored
`response` is exactly what was sent.

A time that cannot be answered is 422 before the model runs. The `detail` holds `message`,
`reason` and `boundary`. The boundary is always inside the forecastable window, from the first
to the last forecastable period's start, so sending it as the `target` is answered:

| `reason` | Meaning | `boundary` |
|---|---|---|
| `not_a_period` | no period contains the time but a forecastable one follows (a night on a session grid, a holiday on a market grid) | start of the next period |
| `already_observed` | the time is before the end of the origin period, in a period or in a night | start of the first forecastable period |
| `in_forecast_gap` | the period lies in the horizon's `gap` | start of the first forecastable period |
| `beyond_horizon` | the time is at or after the end of the last horizon period, also in a night, and any far-future time | start of the last forecastable period |

On a 10-minute grid with the origin at 11:50 UTC and a horizon of 4 steps:

```bash
curl -s -X POST http://localhost:8001/v1/online/forecast -H "X-API-Key: $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"spec": "spec_a", "series": ["a", "b"], "target": "2026-12-08T12:14:00Z"}'
```

```json
{
  "origin": "2026-12-08T11:50:00Z",
  "target_period": {"start": "2026-12-08T12:10:00Z", "end": "2026-12-08T12:20:00Z"},
  "h": 2,
  "rows": [
    {"series_id": "a", "ds": "2026-12-08T12:10:00Z", "h": 2, "mean": 101.3,
     "quantiles": {"q10": 99.1, "q50": 101.3, "q90": 103.6}}
  ]
}
```

(`spec`, `spec_version`, `model_version`, `as_of`, `stale` and the rows of `b` are as without
`target`.) On a daily market-day grid a `target` of any time on Friday 2026-12-11 in the grid's
timezone returns that day's period, and a time on the holiday Thursday 2026-12-10 is 422 with
`reason: not_a_period` and `boundary` set to Friday's start (when Friday is inside the horizon), for example
`2026-12-11T05:00:00+00:00` for `America/Toronto`.

Matching a past moment (the forecast as it was at that time) is not supported; see I-40.

With `PEYTO_SERVE_SPECS=*` serve lists `core.specs` at every refresh and serves each stored spec.
A spec stored after a refresh is unknown (404) until the next one, and a spec that has no
champion yet answers 503 without making `/readyz` fail. In both modes a spec that is added or
promoted shows up and `/readyz` reflects it with a lag of up to one `PEYTO_SERVE_REFRESH_SECONDS`
(default 60 s).

serve is under the compose profile `serve`: a plain `docker compose up` does not start it (it
exits with status 2 without `PEYTO_SERVE_SPECS`). Start the stack with it using
`PEYTO_SERVE_SPECS=entity_daily docker compose --profile serve up`.

serve keeps a small connection pool to the platform database. API keys are looked up through
it and cached per key for 30 seconds, so a revoked key can still be used for up to 30 seconds.
The request log is written after the response is sent. Specs and their grids are reloaded with
the models every `PEYTO_SERVE_REFRESH_SECONDS`, so a response always pairs one spec version with
its model. `overrides` in the request body are not supported yet and answer 422.

### Monitoring (monitor)

`peyto-monitor --config monitoring.yaml` runs two loops in one process. The **checks loop**
runs every `--interval` seconds (default 60, `PEYTO_MONITOR_INTERVAL`): the job-health,
deadline and online freshness and skew checks, the alert rules, the decay-triggered retrain, and
then a `monitor` row in `monitoring.heartbeats` (the dead man's switch input: probe its age
from outside, since a stuck monitor cannot report itself). The **claim loop** is the worker loop
on the `monitoring` queue and runs the evaluate handler. SIGTERM stops both. A database error
ends the process (exit 1) so the supervisor restarts it; alert state lives in Postgres.

| Variable | Meaning |
|---|---|
| `PEYTO_MONITOR_DSN` | platform Postgres as `monitor_role` (required) |
| `PEYTO_MONITOR_API_DSN` | platform Postgres as `api_role`; creates decay retrain chains and promotes. Unset: decay retrain is off |
| `PEYTO_AUTO_PROMOTION` | default `1`. `0`, `false`, `no` or `off` makes `promotion: auto` rules behave like `approve` |
| `PEYTO_ALERT_WEBHOOK` | the webhook url `deploy/monitoring.yaml` posts to; empty: alerts are only recorded. The url is a secret: use `PEYTO_ALERT_WEBHOOK_FILE` or `PEYTO_ALERT_WEBHOOK_SECRET` so it never shows in `docker compose config` |
| `PEYTO_FEATURE_SOURCE`, `FEAST_PG_*` | the offline history for evaluate and the skew check (`feast_worker`) |
| `PEYTO_MONITOR_ONLINE_USER` | Feast login for the skew check's online reads, default `feast_serve` (SELECT only); the check runs only with `PEYTO_FEATURE_SOURCE=feast` |
| `PEYTO_REGISTRY`, `MLFLOW_TRACKING_URI` | the registry; auto-promotion moves its aliases |

`monitoring.yaml` has an optional default `webhook`, named `webhooks`, and `rules`
(`name`, `check`, optional `op` and `threshold`, `for` consecutive cycles, `severity`,
`webhook`); `${VAR}` and `${VAR:-default}` are expanded from the environment. Checks:
`job_failed`, `heartbeat_age_s`, `queue_oldest_pending_s`, `deadline_missed`, `online_freshness`
and `online_skew`. `deploy/monitoring.yaml` is the default set and is mounted by compose.
A rule opens one alert per breach and posts once; it posts once more when it recovers, never
before the open post was delivered. The count of a rule's consecutive breaching cycles (`for`) is
kept in `monitoring.streaks`, so a restart does not reset it. Each cycle resolves, with one post
and a `reason` (`rule removed`, `check not running`), the open alerts of a rule that is no longer
in the file or whose check is not running at all (a check that failed this cycle keeps its
alerts). `job_failed` reports failures since the newest `job_failed` row in
`monitoring.data_checks`, so a restart does not re-alert; `queue_oldest_pending_s` counts from
when a job became runnable (creation, `not_before` and its upstream jobs' finish, whichever is
last); `deadline_missed` is one alert per spec and rule, listing up to 20 missed origins.

**Decay-triggered retrain.** A spec's retrain rule with `on: {skill_below, for_origins}` fires when
the last `for_origins` origins forecast by the current champion are all below the threshold; only
origins whose every horizon has matured count (`monitoring.origin_skill`, written by `evaluate`),
so after a promotion the new champion starts a fresh count. The monitor then creates a `backtest`
and `train` chain (key `retrain:<spec>:<rule>:<last origin>`, submitted by `system:decay`); both
steps carry the rule's strategy, budget and window, and the gate only accepts a backtest run on
the window the version was trained on. Only one retrain per spec runs at a time and a `full` rule
wins over an `incremental` one. Every firing is a row of `monitoring.retrains` (unique per spec,
rule and last origin): `triggered`, `superseded` (with the reason), then `promoted`,
`gate_failed`, `skipped_disabled` or `error`.

Auto-promotion is deliberately narrow. A finished retrain is promoted, through the full promotion
gate with the approver `system:auto` in the audit log (`core.promotions`; roll back with the usual
call), only if `PEYTO_AUTO_PROMOTION` is on when the monitor sees it finished and the spec's
current rule of that name still says `promotion: auto`. Otherwise the row becomes
`skipped_disabled` and stays that way: turning the flag on later never promotes old versions.
A failed gate is `gate_failed` and waits for a human. A transient failure (registry, gate setup,
promotion or database error) is `error`, retried every cycle with exponential backoff (1 min
doubling, at most 1 h) up to 5 attempts, after which the version waits for a human. A version
that is already champion is recorded `promoted` without promoting again. Run
`SELECT * FROM monitoring.retrains ORDER BY updated_at DESC` to see where each one stands.

`GET /v1/monitoring/{spec}/accuracy?by=h|origin|model_version` (any role) and the console's
Accuracy page read the scored forecasts.

### Scheduler

`peyto-scheduler` is the built-in scheduler and runs as the `scheduler` service of the default
stack. It reads `GET /v1/schedules` and creates chains through `POST /v1/chains`, and does nothing
else: no database, feature store or registry access (SCH-1 to SCH-4). It fires
`on: period` rules at `period end + data_lag` of each period of the spec's grid, `cron` rules at
their own times (in the spec's time zone), and the cron retrain rules as a `backtest` + `train`
chain that carries the rule's strategy, window, budget and replay. It always sends the scheduled
instant (`scheduled_at`), never "now"; the API derives the origin and collapses repeats, so a
duplicate or replayed tick creates no new chain. When two retrain rules fall on the same instant,
a `full` rule wins over an `incremental` one (RET-5) and the log shows the other as
`superseded`. After downtime it catches up the missed instants of the last `--catch-up` (default
1 h); a longer outage needs a backfill. A request is retried with backoff on a connection error
or a 5xx answer, never on a 4xx (the fire is logged as rejected and skipped). The optional state
file (`--state`, in the `schedulerdata` volume) only avoids re-sending; losing it is harmless.

**Its API key.** The scheduler has its own key with the `service` role, which may create chains
and nothing administrative. Create it once, after the API is up, and give it to the scheduler:

```sh
docker compose exec api peyto-api create-key --principal scheduler --roles service \
  | docker compose exec -T scheduler sh -c 'umask 077; cat > /var/lib/peyto/scheduler/key'
```

The file is re-read on every tick, so no restart is needed; until a key exists the scheduler
stays up and idle. Alternatively set `PEYTO_SCHEDULER_KEY` (for example in `.env`), which takes
precedence, or point `--key-file` / `PEYTO_SCHEDULER_KEY_PATH` at a secret mounted by your
platform. The variable is `_PATH`, not `_FILE`, on purpose: `NAME_FILE` variables are resolved once
at start (see Resolving secrets) and the scheduler needs to re-read this one. Revoke a key with `DELETE /v1/keys/{sha256}` and write the new one to the same file.

| Variable or option | Meaning |
|---|---|
| `--api`, `PEYTO_SCHEDULER_API` | API URL (compose: `http://api:8000`) |
| `--key-env` (default `PEYTO_SCHEDULER_KEY`), `--key-file`, `PEYTO_SCHEDULER_KEY_PATH` | where the key comes from |
| `--tick`, `PEYTO_SCHEDULER_TICK` | seconds between ticks (default `60s`) |
| `--catch-up`, `PEYTO_SCHEDULER_CATCH_UP` | how far back a missed instant is still fired (default `1h`); must be at least `--tick` |
| `--state`, `PEYTO_SCHEDULER_STATE` | the last-fired JSON file (optional) |
| `--once` | run one tick and exit (exit 1 if the API was unreachable) |
| `--backfill SPEC --start T --end T [--rule NAME]` | one chain per grid period of `SPEC` in `[start, end)` through `/v1/specs/{name}/origins`; `--rule` picks the `on: period` rule when a spec has several |

A cron retrain rule with `promotion: auto` is promoted like a decay retrain: when the API creates
its chain it records a `monitoring.retrains` row (`trigger = 'cron'`), and the monitor, once the
train has finished, runs the full gate and promotes as `system:auto` only while
`PEYTO_AUTO_PROMOTION` is on and the rule still says `auto`. A `promotion: approve` rule leaves
the challenger for a human.

An official predict created by a chain has no model version: the inference worker resolves
`@champion` when it runs it and records the version on the job and in the run manifest
(`predict.resolved_from`). With no champion the job fails with "no model version pinned and
SPEC has no champion"; resend the chain (`POST /v1/chains`, same origin) after promoting one.

**Which scheduler to use.** All three send the same `POST /v1/chains` calls with the same
instants, so you can switch between them without touching specs or data.

| | Built-in loop (default) | Prefect profile | Plain cron |
|---|---|---|---|
| Runs as | the `scheduler` service | `prefect-server` + `prefect-scheduler` (profile `prefect`) | your crontab |
| Good for | most installs: nothing else to run | teams that already run Prefect and want run history, retries and a UI for schedules | hosts that already have cron and few rules |
| Catches up after downtime | yes, the last `--catch-up` | per Prefect's late-run handling; longer gaps need a backfill | no; run `peyto-scheduler --backfill` for the gap |
| New rules or specs | picked up on the next tick | restart `prefect-scheduler` (deployments are built at start) | edit the crontab |
| Cost | none | a Prefect server and a second image with Prefect | none |

Run only one of them against a stack. Two would only create each chain twice, which the API
collapses, but there is no reason to.

**Prefect profile.** `docker compose --profile prefect up -d prefect-server prefect-scheduler`
(Prefect 3.9.6, `prefecthq/prefect:3.9.6-python3.12` for the server; the UI is on
http://localhost:4200). Set `PEYTO_SCHEDULER_MODE=prefect` (in `.env` or the shell) before
starting: the built-in `scheduler` then exits without firing anything and `prefect-scheduler`
refuses to start without it, so the two never run together (otherwise every chain is fired twice).
Outside Compose, do not run `peyto-scheduler` next to Prefect, or set the same variable.
`prefect-scheduler` is the platform Dockerfile built with the `prefect` extra
(`PEYTO_EXTRAS` build argument; the platform image has no Prefect and never imports it). It uses
the same key as the built-in scheduler (`PEYTO_SCHEDULER_KEY` or the key file in the
`schedulerdata` volume). On start it reads `GET /v1/schedules` and serves one deployment per
rule named `<spec>--<rule>`: a cron rule runs on its own cron and time zone, an `on: period`
rule polls every `PEYTO_PREFECT_POLL_SECONDS` (60) and plans the last two polls. Each flow run
calls the same planner and `post_chain` as one built-in tick for that rule, so RET-5 and the
idempotency are unchanged; a run fails and is retried (twice, 30 s apart) when the API is
unavailable. Outside Compose: `pip install 'peyto[prefect]'`, set `PREFECT_API_URL` and run
`peyto-scheduler-prefect`.

**Cron instead of the loop.** Any scheduler that makes the same calls works: one crontab line per
rule of `GET /v1/schedules`, for example
`* * * * * curl -fsS -H "X-API-Key: $KEY" -H 'Content-Type: application/json' -d "{\"spec\":\"s\",\"steps\":[\"predict\"],\"scheduled_at\":\"$(date -u +\%FT\%TZ)\"}" http://api:8000/v1/chains`
for an `on: period` rule (a minute tick; the API turns each tick into at most one chain per period)
and the rule's own cron expression for a `cron` rule.

### Lineage (OpenLineage, Marquez)

Every job attempt emits OpenLineage events (`START` when a worker claims it, `COMPLETE` or `FAIL`
when it ends, after the publish for predict), so any forecast traces back to its feature views,
model version and spec. The generic worker loop does this for every kind, `evaluate` runs of the
monitor included; promotions and rollbacks (the API's, and the monitor's auto-promotion) emit one
`{spec}.promote` `COMPLETE` with the new champion version as input and the alias as output. An
attempt that ends without finishing (a deferral, a lost lease) emits `ABORT`. The run id is
`core.runs.id`, the same UUID as the MLflow `platform_run_id` tag.

Marquez is always on in the compose stack: `marquez` (`marquezproject/marquez:${MARQUEZ_VERSION}`,
default 0.51.1) on its own Postgres `marquez-db`, never the platform one. `api`, `worker-exp`,
`worker-inf` and `monitor` start after Marquez has started, never after it is healthy (lineage never
blocks startup; a failed delivery is counted and dropped), and send events to `http://marquez:5000`. Open `http://localhost:5002/api/v1/namespaces` for the API;
`docker compose --profile lineage-ui up -d` adds the UI on `http://localhost:3000`. Events carry no
`parent` facet (Marquez would rename the job after its parent), so every job is `<spec>.<kind>`;
a train run reads the `forecast.backtests` dataset the backtest writes.

Configuration is environment only:

| Variable | Meaning |
| --- | --- |
| `OPENLINEAGE_URL` | Marquez (or any OpenLineage HTTP backend); selects the HTTP emitter |
| `OPENLINEAGE_FILE_DIR` | Directory for JSON lines (`events.jsonl`); used when `OPENLINEAGE_URL` is unset. The transport for tests and for a stack without Marquez |
| `OPENLINEAGE_NAMESPACE` | Job namespace (default `forecast-platform`) |
| `PEYTO_LINEAGE_POSTGRES_NAMESPACE`, `PEYTO_LINEAGE_MLFLOW_NAMESPACE` | Dataset namespaces (defaults `postgres://postgres:5432`, `mlflow://mlflow:5000`) |

With neither `OPENLINEAGE_URL` nor `OPENLINEAGE_FILE_DIR` lineage is off. The HTTP emitter queues
events and posts them from a background thread with a 2 s timeout and no retry, so emission never
delays or fails a job. A failed delivery is logged (`lineage_emit_failed`) and counted: on the
monitoring queue as a `lineage_emit_failed` row in `monitoring.data_checks`, and everywhere in
the run manifest of the worker's next attempt (`lineage_emit_failed`: the worker's count so far).
The client is the `lineage` extra (`openlineage-python`, pinned), installed in the image.

The Marquez settings come from `deploy/marquez.yml`, the image's `marquez.dev.yml` with the
database name, user and password read from `POSTGRES_DB`, `POSTGRES_USER` and `POSTGRES_PASSWORD`
(the dev file hard-codes them) and OpenSearch switched off (`search.enabled: false`). Other
variables of the 0.51 image: `POSTGRES_HOST`, `POSTGRES_PORT`, `MARQUEZ_PORT`,
`MARQUEZ_ADMIN_PORT`. The UI reads `MARQUEZ_HOST` and `MARQUEZ_PORT`. Like the other databases,
`marquez-db` trusts connections in dev; set a password there for production.

### Registry settings

The API, serve, the monitor and both workers read the registry location from the same variables:
`PEYTO_REGISTRY` (`filesystem` or `mlflow`, default `filesystem`), `PEYTO_REGISTRY_ROOT`
(required for `filesystem`), `MLFLOW_TRACKING_URI` (required for `mlflow`) and the optional
`MLFLOW_REGISTRY_URI` and `PEYTO_MLFLOW_ARTIFACT_ROOT`. The inference worker wraps the registry
read-only. The compose stack sets `PEYTO_REGISTRY=mlflow` and
`MLFLOW_TRACKING_URI=http://mlflow:5000` on `api`, `serve`, `worker-exp` and `worker-inf` (the
cloud overlay adds the `/mlflow` path).

`PEYTO_DEPS_CHECK` (`warn`, `refuse` or `off`, default `warn`) is read by serve and the workers.
When a predict job, an incremental train or serve loads a model version, the versions recorded at
registration for what the plugin requires (transitively, with the extras it asks for) are compared
with the installed ones. The plugin's own distribution, `peyto` included, is not compared:
`plugin_version` and the loader cover it. `warn` logs each drift once and never fails, even when
the check itself cannot run. `refuse` fails the predict job, falls back to a full retrain for an
incremental train, and keeps serve from loading the version (one warning, not one per refresh).
`off` skips the check. The result is cached per version for the life of the process. The API and
the backtest do not check: the API's environment is not the worker's, and a backtest refits the
champion from its params without reading the saved artifact. Any other value stops the process at
start. Versions registered without a recorded environment are not checked.

### Retrying a failed official predict

Submitting the same official run again (`POST /v1/runs` with `kind: predict` and the same spec and
origin, as `service` or `admin`) resets the job when it is `FAILED` or `CANCELLED`: same job id,
state back to `PENDING`, a fresh retry budget, and `"reset": true` in the response. A job that is
`PENDING`, `RUNNING` or `SUCCEEDED` is returned unchanged with `"reset": false`. Resending the chain
through `POST /v1/chains` does the same for every failed step of the chain.

## Deployment file

One file, `peyto.deploy.yaml`, describes one deployment: where it runs (`target`), how many of each
service run, the front door and where its secrets live. It holds no secret values, and no field
could: unknown keys are rejected and an error message names fields, never the values it found.
`compose.yaml` and `compose.cloud.yaml` stay the hand-written source of truth. `peyto-deploy` only
writes what they need on top, and nothing in the services reads the deployment file.

Five examples sit in `deploy/examples/`.

| File | Target | Use |
|---|---|---|
| `dev.peyto.deploy.yaml` | `compose` | The local dev stack with the serve and lineage profiles. |
| `dev-data-dir.peyto.deploy.yaml` | `compose` | The dev stack with its data in a folder you choose (Where the data lives). |
| `cloud.peyto.deploy.yaml` | `compose-cloud` | The cloud rehearsal with secret files in `./secrets`, two replicas of api and serve. |
| `cloud-keychain.peyto.deploy.yaml` | `compose-cloud` | The same rehearsal with every secret in the OS keychain (Secrets on your machine). |
| `aws.peyto.deploy.yaml` | `aws` | AWS on ECS Fargate, rendered to OpenTofu variables (see [deploy-aws.md](deploy-aws.md)). |

Azure and GCP are planned targets. The file accepts `target: azure` and `target: gcp` and
validates them, but `peyto-deploy render` and `check` stop with a message that the target has no
renderer yet. See [deploy/azure/README.md](../deploy/azure/README.md) and
[deploy/gcp/README.md](../deploy/gcp/README.md).

A developer's own file, `peyto.deploy.yaml` at the repository root, is git-ignored.

```bash
uv run peyto-deploy -c deploy/examples/cloud.peyto.deploy.yaml render
uv run peyto-deploy -c deploy/examples/cloud.peyto.deploy.yaml compose -- up -d --build
uv run peyto-deploy -c deploy/examples/cloud.peyto.deploy.yaml check --live
uv run peyto-deploy -c deploy/examples/cloud.peyto.deploy.yaml compose -- down -v
```

`render` writes three files into `build/deploy/<name>/` (override with `--out`) and prints the
command.

- `peyto.env` holds the interpolation variables the compose files read, with no secrets.
- `compose.peyto.yaml` is a last `-f` file with the replica counts.
- `command.txt` is the exact `docker compose` command.

`check` validates the file, confirms that the rendered files are fresh and, for the file store,
that every secret file exists (it names the missing ones and never reads a value). With `--live`
it also probes the running deployment: the API health endpoint, and a redirect to the sign-in page
for the console and MLflow on the cloud rehearsal. It needs the `deploy` extra for `httpx`.

`compose -- <arguments>` runs `docker compose` with the project name, env files, compose files and
profiles of the rendered command, and refuses to run when the rendered files are missing or stale.
Every compose command for a rendered deployment, `down` and `logs` included, should go through it
so it sees the same project and files.

`compose` needs Docker Compose 2.24 or newer, because the command can carry two `--env-file`
flags, and it stops with a message on an older version. `check` also compares the port in the Dex
issuer inside the `dex_config` secret with `front_door.https_port`, and fails with both ports if
they differ (regenerate with `peyto-secrets init --store file --https-port N`, see Secrets and
generating them).

A `.env` at the repository root still applies. Passing `--env-file` switches Compose's own lookup
off, so the command names `.env` first and `peyto.env` second, and the rendered values win.

| Field | Meaning |
|---|---|
| `version` | Always `1`. |
| `name` | Lowercase letters, digits and hyphens. It becomes the compose project name and the secret namespace. |
| `target` | `compose`, `compose-cloud` or `aws`; `azure` and `gcp` are planned. |
| `image` | `tag` of the peyto image (default `local`), `mlflow_tag`, and for aws a `repository`. |
| `secrets` | `store` (`none` for compose, `file` or `keychain` for compose-cloud, `aws` for aws), `dir` for the file store, and optional `namespace` and `prefix`. |
| `services` | Per unit `replicas` (and on aws `cpu` and `memory`); `worker_exp` and `worker_inf` also have `drain_seconds` (default 90); `serve` also has `enabled` and `specs`; `scheduler` is `builtin`, `prefect` or `off`. |
| `storage` | `data_dir`: an absolute host path for the persistent data of the compose targets (Where the data lives). Unset keeps Docker-managed volumes. |
| `front_door` | `host`, and for compose-cloud `https_port` and `bind`. |
| `sso` | `provider`: `none` for compose, `dex` for compose-cloud, `cognito` for aws. |
| `lineage` | Marquez on or off. Compose targets always run it. |
| `aws` | Region, certificate, network and database sizes. Only for target aws. |

The rules per target are checked when the file loads.

- Replicas above one for api, serve, console or mlflow need `compose-cloud` or `aws`, because the
  dev stack publishes one port per service.
- `compose-cloud` needs `front_door.host` to be `peyto.localhost`, always runs serve and never
  takes an `aws` section.
- The monitor is a singleton, at most one replica.
- On `aws`, a worker's `drain_seconds` is at most 105 (see Worker drain and preemption).
- `aws` needs an `aws` section, a public host name, `lineage: false` and a scheduler other than
  `prefect`, and each unit's CPU and memory must be a Fargate combination.

## Where the data lives

By default every compose stack keeps its data in Docker named volumes, prefixed with the project
name (`peyto_pgdata`, `peyto_mlartifacts` and so on for the dev stack). `docker volume ls` lists
them and `docker volume inspect peyto_pgdata` shows the `Mountpoint`, which on Docker Desktop is
inside its virtual machine and not a folder you can open. `docker compose down -v` deletes them.

For a permanent, known location, set `storage.data_dir` in the deployment file (see
`deploy/examples/dev-data-dir.peyto.deploy.yaml`).

```yaml
storage:
  data_dir: /srv/peyto-data
```

The path must be absolute. `peyto-deploy` then declares each persistent volume as a local-driver
volume bound to `<data_dir>/<name>/<volume>` (`<name>` is the deployment name, so two deployments can share one `data_dir` without sharing a database), so the service definitions stay as they are and the model
launcher's volume-subpath mounts of `peyto-runs` keep working. The folders are
`pgdata`, `feastdata`, `marquezdata`, `mlartifacts`, `schedulerdata`, `prefectdata`,
`registry-data` and `peyto-runs` on `compose`, with `miniodata` and `caddy-data` in place of
`mlartifacts` on `compose-cloud`. The `workdir-*` volumes stay Docker-managed: they are scratch
space that a worker rebuilds on every job (see Local dev stack). `aws` rejects the field, because
its data lives in RDS, EFS and S3.

`peyto-deploy render` creates the folders, and `compose` creates any that are missing before every
command except the read-only ones (`ps`, `logs`, `config`, `down`, `stop` and the like), because Docker refuses to start a bind volume whose folder does not exist. `check`
reports a missing folder, and a `data_dir` this user cannot write to. With `data_dir` set,
`down -v` no longer deletes the data: it removes the volume definitions, and the next `up` binds
the same folders again. To start empty on purpose, stop the stack and delete the folder.

Back up by stopping the stack (`compose -- down`) and copying the whole `data_dir`, or, with the
stack running, by taking `pg_dump` of the databases (`docker compose exec postgres pg_dump -U
postgres forecast_app`, and the same for `mlflow`, and on `feast-db` and `marquez-db`). A copy of
a running Postgres folder is not consistent. Model run files in `peyto-runs` and MLflow artifacts
in `mlartifacts` are plain files and can be copied at any time.

Permissions. On Docker Desktop (macOS) file sharing maps ownership, so nothing needs setting; the
folder must sit in a path Docker Desktop shares (your home folder or `/private/tmp` are). On
Linux, create `data_dir` yourself or run `peyto-deploy` as a user who can write it; the folders
it creates belong to that user. The Postgres images change the owner of their own folders
(`pgdata`, `feastdata`, `marquezdata`) when they start as root. The services that run as uid
10001 (`mlflow`, the workers, the scheduler and the launcher's model runs) need to write the
others, so change their owner once, after `render` and before the first start.

```bash
uv run peyto-deploy -c peyto.deploy.yaml render
sudo chown -R 10001:10001 /srv/peyto-data/peyto/{mlartifacts,schedulerdata,peyto-runs}
```

On compose-cloud, `miniodata` and `caddy-data` take the place of `mlartifacts`; their images
run as root, so they need no change.

Do not move `data_dir` under a running stack: Compose refuses a volume whose
definition changed. After changing it, or after adding it to a deployment that already has named
volumes, run `down -v` once; the old named volumes (and their data) are then deleted, so copy
anything you need first. The `docker compose up` without `peyto-deploy` always uses the named
volumes: the data folder is a `peyto-deploy` feature.

## Model execution settings

Model runs go through an executor (see `docs/model-runner.md`). The defaults change nothing: a
deployment without these settings runs every model in the worker's own process.

| Variable | Read by | Meaning |
|---|---|---|
| `PEYTO_EXECUTOR` | workers | `inprocess` (default), `subprocess`, `launcher` (model containers through `peyto-launcher`, see below), `docker` (the Docker socket in the worker itself, for tests and workers that run on the Docker host) or `ecs` (Fargate tasks, see `docs/deploy-aws.md`). |
| `PEYTO_EXECUTOR_BACKEND` | api, monitor | The executor the workers use, so job creation and the promotion gate can refuse what no worker could place. Only a container backend (`launcher`, `docker`, `ecs`) lets a spec use a model image. Default `inprocess`. |
| `PEYTO_EXECUTOR_PROFILES` | api, workers, monitor | A JSON object of named resource profiles for `model.compute`, for example `{"big": {"cpu": 4, "memory_mib": 16384, "isolated": true}}`. Keys: `cpu`, `memory_mib`, `gpu`, `wall_seconds`, `disk_gib`, `isolated`; a key left out takes the default profile's value, and `default` always exists. A profile with `gpu > 0` is isolated. An unknown name in a spec is a validation error. |
| `PEYTO_RUNS_DIR` | workers | Where file-based executors keep run directories (default `<PEYTO_WORKDIR>/runs`). |
| `PEYTO_RUN_GRACE_SECONDS`, `PEYTO_RUN_DIR_RETENTION_HOURS` | workers | The sweeper spares a run younger than the grace period (default 3600), and deletes the directories of runs no live job names after the retention (default 24 hours). |

## Model containers on Docker

With `models.executor: docker` on a compose target, a model that needs its own image (its plugin
is not installed in the platform image, its spec pins `model.image`, or its `model.compute`
profile is isolated) trains, backtests and predicts in a container with no network. Models that
the platform image can run keep running in the worker's process, as fast as before. Without the
setting, nothing changes: `models.executor: inprocess` renders and runs exactly as before.

```yaml
models:
  executor: docker
  allowed_repositories: [localhost:5050/peyto/models]
  profiles:
    default: {cpu: 1, memory_mib: 2048, wall_seconds: 21600}
    big: {cpu: 4, memory_mib: 16384, isolated: true}
```

`deploy/examples/dev-docker.peyto.deploy.yaml` is a ready example. `peyto-deploy render` adds the
`executor` compose profile, the `model-launcher` service and the worker settings
(`PEYTO_EXECUTOR=launcher`, the profiles, the runs volume and the grace and retention times).

### The launcher and the Docker socket

Mounting `/var/run/docker.sock` is root on the Docker host: `containers/create` accepts
`Privileged`, `Binds: ["/:/host"]` and `PidMode: host`, and socket proxies filter paths, not
bodies. So a worker never gets the socket. Only `peyto-launcher` (the `model-launcher` service)
does, and it takes a few validated fields: a run key and launch id (hex of a fixed length, because
they are volume subpaths), a job, a queue, a profile name from its own configuration and an image
pinned by digest whose repository equals an entry of `models.allowed_repositories` exactly (never
as a prefix). It builds every container from a fixed template: no network, a read-only root, a
1 GiB `/tmp`, no capabilities, `no-new-privileges`, uid 10001, the profile's CPU and memory, 512
processes and the environment `HOME=/tmp` only. It sets the labels itself and mounts only
subpaths of the runs volume (`<run_key>/in` read-only and `<run_key>/launches/<id>/out`
read-write); it never touches run files. A compromised worker can therefore at most start allowed
images, with no network, on those subpaths. The launcher sits on an internal `launcher` network
that only the workers join, and answers only to a bearer token (`launcher_token`, a secret on
`compose-cloud`; the dev target runs it with `PEYTO_LAUNCHER_INSECURE_DEV=1`, and the launcher
refuses to start without a token on a non-loopback address unless
`PEYTO_LAUNCHER_INSECURE_NETWORK=internal` says its network is internal, which the dev target sets).
The launcher container is read-only, drops every capability and sets `no-new-privileges`. On a Linux host set
`DOCKER_GID` to the group of the Docker socket (`stat -c %g /var/run/docker.sock`) so the launcher
does not run in root's group; the default `0` is what Docker Desktop needs. A socket the launcher
cannot open makes it exit with a message that names the variable.

The grant is still root-equivalent for whoever controls the launcher process. Rootless Docker or
Podman, or gVisor (`runsc`) as the daemon's default runtime, are host hardening that this stack
documents and does not build. ECS (and Kubernetes later) is the answer for anything multi-tenant.

Volume subpaths need Docker Engine 26 or newer (API 1.45); an older engine makes the launcher exit
with code 2 at start. Set `"live-restore": true` in `daemon.json`: without it a daemon restart or
upgrade kills every running model container, and the launcher logs a warning at start when it is
off.

### Building images locally

The `registry` profile starts a local registry on `127.0.0.1:5050`. Build the base and the model
image into it (see [model-runner.md](model-runner.md)), with that address as the repository
prefix, and list `localhost:5050/peyto/models` in `allowed_repositories`:

```bash
docker compose --profile registry up -d registry
uv run peyto-model base build --repository localhost:5050/peyto/base
uv run peyto-model image build --plugin my_plugin --repository localhost:5050/peyto/models ...
```

To check the whole path on one machine, render `deploy/examples/dev-docker.peyto.deploy.yaml`,
start it with the `registry` profile as well, build the base image and the test plugin
`tests/fixtures/plugins/needs_extra_dep` into the registry (install both in a separate venv first,
so `peyto-model` sees the plugin), then run
`PEYTO_SMOKE_PROJECT=peyto uv run python scripts/compose_smoke.py --plugin needs_extra_dep`. Its
backtest, train and predict run in model containers, and serve refuses the champion, because
online serving runs in-process.

### What happens on a deploy

A container run outlives its worker. When a worker stops while it waits for one, it does not use
the drain window: it releases the job at once (reason `worker stopping; run detached`) and leaves
the container running, and the job is back in `PENDING` within seconds. The next attempt finds the
earlier attempt's run in its run manifest and adopts it when the run is still going or ended
with an ok result, without fitting again. A run that failed, ran out of memory or vanished is
started again, reusing the backtest folds it had finished. An in-process run keeps the drain
window described below, even on a worker that has a container backend.

For this to work the inputs have to be the same, so a train or backtest that was preempted builds
its inputs at the earlier attempt's knowledge time (`executor.inputs_as_of`), and the run key
stays stable across any number of releases. A job that was detached more than 10 times fails
(`preempted too many times`); the cap is the same one as for in-process runs.

A worker only kills a run it knows is unwanted. When it loses its lease it reads the job's state
on a fresh connection and kills the container only when the job is cancelled, failed or
succeeded. A database blip, or a job another worker has already adopted, never kills a training.
Cancelling a running job therefore takes up to about 70 seconds: the keeper notices within its 30
second heartbeat, the worker polls every 5 seconds, then the container gets SIGTERM and SIGKILL
after 30 seconds.

One sweeper per deployment (a thread of the workers, serialized by an advisory lock) removes the
rest. A run is live when an attempt of a pending or running job in any queue names its run key, or
when it started less than `run_grace_seconds` ago. Runs that are not live are killed and removed,
a run is killed even when named once it passes its wall time plus an hour, and run directories of
runs that are not live are deleted after `run_dir_retention_hours`.

## Worker drain and preemption

When a worker stops (a deploy, a scale-in, Ctrl-C) it stops claiming jobs and lets the running job
continue for `drain_seconds`. If the job finishes in that time, nothing else happens. If not, the
worker releases the job at once: it goes back to `PENDING` and another worker claims it again,
without waiting for the 120 second lease to run out. A second SIGTERM or SIGINT during the drain
releases at once.

A release is a preemption and does not spend an attempt. Before this, a worker killed by the
platform left an expired lease, which counted as a failed attempt, so three deploys during a long
train failed the job with "lease expired; out of attempts". A preemption raises `deferrals` the
way a deferral does, so `max_attempts` still counts only real failures. A separate cap of 10
preemptions fails a job that never gets to finish (`preempted too many times`), and a resend
starts the count again. The old worker's later finish or publish is refused by the fence, so a
result is published once. The run row of a released attempt has `preempted = true`.

The window is set per worker queue in the deployment file and reaches the worker as
`PEYTO_WORKER_DRAIN_SECONDS` (or `peyto-worker --drain-seconds N`). 0 releases at once.

```yaml
services:
  worker_exp: {drain_seconds: 900}
  worker_inf: {drain_seconds: 30}
```

The platform waits `drain_seconds + 15` before it kills the container, and the extra 15 seconds
cover the release, the lineage flush and the exit. On `compose` and `compose-cloud` the renderer
writes that as `stop_grace_period` for the worker services and there is no upper limit. On `aws`
the limit is 105 (see [deploy-aws.md](deploy-aws.md)).

To pick a value, read the `job_durations` check of the monitor. Over the last 7 days of finished
runs it reports p50, p95 and the maximum per queue and job kind, plus how many runs were
preempted, in `monitoring.data_checks` and in the context of its alert. When a kind's p95 is longer
than the queue's window it raises a `job_durations` alert such as "worker-exp: train p95 14m12s >
drain 90s; these jobs are handed back on every deploy". It suggests p95 plus 20 percent, capped at
what the platform allows. A kind that was preempted and never finished, or whose longest preempted
run reached the window, raises it as well, since such jobs have no p95. The alert needs the
condition on two scans in a row (the scan runs at most every 10 minutes). `peyto-deploy check --live` does not report this, since it only makes
unauthenticated requests and cannot read the queue. A job that is handed back starts over, because
backtests do not resume (issue I-39). A container per run for long training is the longer answer
(I-23, approach C).

## Cloud rehearsal (compose.cloud.yaml)

`compose.cloud.yaml` is an overlay that runs the same stack the way production does: every login
has a password, Postgres only speaks TLS, no secret is an environment value, the networks are
private, Caddy is the only way in, and the console and MLflow need a single sign-on login. It is a
rehearsal on one machine. MLflow keeps its artifacts in MinIO (Artifacts).

```sh
uv run peyto-secrets init --store file           # writes ./secrets (see Secrets and generating them)
docker compose -p peyto-cloud -f compose.yaml -f compose.cloud.yaml up --build
```

- **Compose 2.24.4 or newer** is required: the overlay uses `!reset` and `!override` to remove the
  base file's trust auth, plain DSNs and published database ports (`docker compose version`).
- **Docker Engine 25 or newer** is required by the overlay: it sets `start_interval` on the
  healthchecks (fast probes while a container starts), which older engines reject. The base file
  does not use it, so the dev stack still runs on older engines (`docker version`).
- **Use a fresh project and fresh volumes** (`-p peyto-cloud`; `docker compose -p peyto-cloud ...
  down -v` to start over). `POSTGRES_PASSWORD_FILE`, the TLS settings and the Marquez role are
  applied by the Postgres image only when it initialises an empty volume; the dev stack's volumes
  (trust auth, no passwords) must not be reused. To keep the secrets elsewhere set
  `PEYTO_SECRETS_HOST_DIR` (default `./secrets`) for every `docker compose` command.
- **Bind address:** Caddy publishes on `${PEYTO_BIND_ADDR:-127.0.0.1}`, so the overlay is
  reachable from this machine only. To let other machines in, set `PEYTO_BIND_ADDR=0.0.0.0` (or a
  specific interface address) for every `docker compose` command, and make sure the names in the
  certificate and in the Dex issuer (`peyto.localhost`) are what your users type. This is a
  deliberate choice: the logins are demo passwords, so do not expose the rehearsal to an untrusted
  network.
- **The secret files are plaintext on the host**, which is fine for a local rehearsal only.
  The keychain store avoids them (Secrets on your machine). Compose mounts a secret with the host file's owner and mode,
  and the peyto services (uid 10001), Dex, oauth2-proxy and Postgres do not run as your user. So
  `peyto-secrets` makes the `secrets/` directory itself mode 0700 and owned by you, which keeps
  other users of the host out, and writes the files the containers read as 0644 (DSNs, keys,
  passwords, the alert webhook, certificates). Only the files no non-root container reads stay
  0600: the TLS private keys (read by root), `ca.key` and the demo passwords and hashes. On a
  Linux host this is the supported setup, but it has only been exercised on Docker Desktop. The
  cloud secret managers (see Resolving secrets) are the way beyond a local rehearsal.

What the overlay adds, with the section that has the details:

- **Postgres:** password and TLS only, `hostssl ... scram-sha-256`, no trust line, no published port
  (Database roles and TLS).
- **Passwords:** `migrate` sets every login role's password after the migrations, and everything
  that logs in waits for it (Database roles and TLS).
- **Keys:** the one-shot `bootstrap-key` registers the admin key and the scheduler's `service` key
  from secret files (API keys).
- **DSNs:** each peyto service reads `<VAR>_FILE=/run/secrets/dsn_<name>` and mounts only its own
  secrets (table under One DSN per component). Feast logins use `FEAST_PG_PW_FILE` with
  `FEAST_PG_SSLMODE=require`. The monitor's skew check reads the online store as `feast_worker`,
  because one process holds one `FEAST_PG_PW`. `PEYTO_ALERT_WEBHOOK_FILE` points at
  `secrets/alert_webhook`, an empty file until you put the webhook URL in it, so the URL never
  shows in `docker compose config`.
- **Images that read no `*_FILE`:** `mlflow` exports `MLFLOW_BACKEND_STORE_URI` (from
  `dsn_mlflow_backend`, login `mlflow_role`) in its entry shell and then `exec`s the server, so
  the URI is in no argument (`ps`, `docker inspect`); `marquez` exports `POSTGRES_PASSWORD` from
  `role_password_marquez_role` in its entrypoint and logs in as `marquez_role` with
  `POSTGRES_URL_PARAMS=?sslmode=require` (appended to the JDBC url in `deploy/marquez.yml`).
  `marquez_role` is created by `deploy/postgres/marquez-init.sh` and owns the `marquez` database.
- **Networks:** `data` (internal) holds the three databases, MinIO and only the services that
  connect to one; `app` (internal) holds the services and nothing else; `edge` holds `caddy` alone,
  because an internal network cannot publish ports. The scheduler, `marquez-web` and the Prefect
  services sit on `app` only (their ports are reset). `serve` is always on
  (`PEYTO_SERVE_SPECS=*` unless you set it).
- **Front door, single sign-on, artifacts:** Caddy, Dex with oauth2-proxy, and MinIO with MLflow
  under `/mlflow` (their own sections).
- **One-off tools:** the profile `tools` has `peyto-load` (loads observations as `feature_loader`)
  and `sdk-client` (a client with the read-only `feature_reader` login). `up` never starts them
  (Data loading).

## Secrets and generating them

### Resolving secrets

Any `PEYTO_*` or `FEAST_*` variable `X` can be given as `X_FILE=/path` or `X_SECRET=ref` instead
of a plain value. With `X_FILE` the service reads the file at start and strips one trailing
newline. With `X_SECRET` it asks the backend chosen by `PEYTO_SECRETS` for `ref`. Setting `X`
together with `X_FILE` or `X_SECRET`, or both suffixes, stops the service with an error that names
`X`. Other variables ending in `_FILE`, such as `AWS_SHARED_CREDENTIALS_FILE`, are left alone;
`PEYTO_SECRETS_PREFIXES` adds more prefixes.

`PEYTO_SECRETS` is one of:

- `env` (default): `ref` is the name of another environment variable.
- `file`: `ref` is a file name under `PEYTO_SECRETS_DIR` (default `/run/secrets`).
- `aws`: AWS Secrets Manager. Install `peyto[secrets-aws]`; the region comes from `AWS_REGION`.
- `azure`: Azure Key Vault. Install `peyto[secrets-azure]` and set `PEYTO_SECRETS_AZURE_VAULT_URL`.
- `gcp`: GCP Secret Manager, latest version. Install `peyto[secrets-gcp]` and set
  `PEYTO_SECRETS_GCP_PROJECT`.

For the cloud backends `ref#key` reads a JSON secret and returns the value of `key`. Secrets are
resolved once, when the process starts, and are not refreshed afterwards (there is no cache and no
TTL): a rotated secret takes effect when the service is restarted.

Every `peyto-*` command resolves its secrets first. If one cannot be resolved it prints the
variable name (never the value) to stderr and exits with code 2.

### Generating secrets

`uv run peyto-secrets init --store file` writes one file per secret into `./secrets/`. The
directory is mode 0700 and git-ignored. The files are 0644, so that the containers' non-root users
can read them (the directory is what protects them on the host), except the TLS private keys,
`ca.key` and the demo passwords and hashes, which are 0600. It creates:

- the superuser passwords of the app, `feast-db` and `marquez-db` servers, and a password for every
  login role (including `feature_reader`, `feature_loader` and `mlflow_role`);
- one DSN file per service with `sslmode=require` and the compose service name as host;
- the bootstrap admin key and the scheduler's key (`pk_` plus 64 hex characters each), and an empty
  `alert_webhook` file for the optional alert URL (never rotated);
- the oauth2-proxy cookie secret and the Dex client secret;
- the MinIO root login (`minio_root_user`, `minio_root_password`) and the login MLflow uses
  (`minio_mlflow_user`, `minio_mlflow_password`, limited to the `mlflow` bucket by `minio-init`),
  with `minio_aws_credentials`, the AWS shared-credentials file that holds only the second;
- a local CA (`ca.crt`, `ca.key`) and a server certificate and key for `postgres`, `feast-db`,
  `marquez-db` and `caddy` (the last also names `peyto.localhost`). The CA and every certificate
  carry key identifiers and the key usages a strict verifier expects; an older CA without them is
  replaced, with a message, and all server certificates are reissued under it while passwords stay.
  The CA also carries a critical name constraint (only `localhost`, `peyto.localhost`, `caddy`, the
  database service names and 127.0.0.1), so if `ca.key` leaks it cannot impersonate other sites to
  a browser or keychain that trusts `ca.crt`. A CA without the constraint is replaced the same way,
  and you trust the new `ca.crt` again;
- for single sign-on, `demo_password_<user>` and `demo_hash_<user>` for the demo users `viewer`,
  `approver` and `admin`, and `dex_config`, the complete Dex configuration (client secret, password
  hashes, issuer).

The Dex issuer contains the public HTTPS port, so run
`uv run peyto-secrets init --store file --https-port 9443` after changing `PEYTO_HTTPS_PORT`; only `dex_config` is rewritten. Existing files are kept, missing ones
are filled in, and the DSN files are rebuilt from the stored passwords, so running it again changes
nothing; `--force` regenerates every file (see below before using it on a stack that has data).
It prints names only, never values. The command needs the `cryptography`, `bcrypt` and `keyring`
packages, which the `secrets-cli` extra and the dev dependency group carry.

#### Rotating with `--force`

`--force` writes new files, but a restart does not apply all of them. The role passwords of the
application and feature logins are set by `migrate` on every start, and the certificates and the
DSN files are read at start, so those follow a restart. The **database superuser passwords**
(`postgres_password`, `feast_db_password`, `marquez_db_password`) and the **`marquez_role`
password** are only applied when Postgres initialises an empty volume. After `--force` on a stack
with data, the files and the databases disagree and `migrate`, and everything else, fail to log
in. Either start from scratch, which deletes the data:

```sh
docker compose -p peyto-cloud -f compose.yaml -f compose.cloud.yaml down -v
uv run peyto-secrets init --store file --force
docker compose -p peyto-cloud -f compose.yaml -f compose.cloud.yaml up --build
```

or, to keep the data, set the new passwords in the databases with the `postgres` OS user (the
local socket uses peer authentication, so the old password is not needed) before restarting:

```sh
dc() { docker compose -p peyto-cloud -f compose.yaml -f compose.cloud.yaml "$@"; }
dc exec -T -u postgres postgres psql -c "ALTER ROLE postgres PASSWORD '$(cat secrets/postgres_password)'"
dc exec -T -u postgres feast-db psql -c "ALTER ROLE postgres PASSWORD '$(cat secrets/feast_db_password)'"
dc exec -T -u postgres marquez-db psql -c "ALTER ROLE postgres PASSWORD '$(cat secrets/marquez_db_password)'"
dc exec -T -u postgres marquez-db psql -c "ALTER ROLE marquez_role PASSWORD '$(cat secrets/role_password_marquez_role)'"
dc up -d --force-recreate
```

The generated passwords use only letters, digits, `-` and `_`, so they are safe inside the quotes.
Automatic rotation is not part of the rehearsal (planned for a later phase). `peyto-secrets init
--force` prints this warning too.

The files are plaintext on disk, which is acceptable for the local rehearsal only. The next
section keeps them out of the repository altogether.

### Secrets on your machine

`peyto-secrets` creates, lists and passes on a deployment's secrets without a plaintext file under
the repository or `secrets/`. It reads `peyto.deploy.yaml` (or `-c FILE`) for the store, the
folder, the namespace and the HTTPS port, and flags override them. Without a file it uses the
keychain under the service `peyto/local`.

- **The keychain store** keeps one item per secret in the OS keychain (macOS Keychain, Windows
  Credential Manager, the Linux Secret Service) through `keyring`, under the service
  `peyto/<deployment name>` (override with `secrets.namespace`). It needs the `secrets-keychain`
  extra, and a headless machine without a keychain should use the file store.
- **`init`** fills the store: `uv run peyto-secrets -c deploy/examples/cloud-keychain.peyto.deploy.yaml init`.
  It prints the names it wrote and never a value. `init --force` rotates every secret, which
  needs a fresh project (`down -v`), because Postgres keeps the old passwords (see Rotating with
  `--force`).
- **`list`** shows `present`, `derived` or `missing` for every secret the overlay declares, and
  exits 1 when one is missing.
- **`exec -- <command>`** runs the command with every secret in its environment as
  `PEYTO_SECRET_<NAME>` (`dsn_api` becomes `PEYTO_SECRET_DSN_API`, `ca.crt` becomes
  `PEYTO_SECRET_CA_CRT`) and returns its exit code. The variables exist for that child only.
- **Compose** reads those variables: for a keychain deployment `peyto-deploy render` declares each
  compose secret with `environment:` instead of `file:`, and `peyto-deploy compose -- ...` runs
  Compose with the variables set. Every compose command, `down` and `logs` included, goes through
  `peyto-deploy compose -- ...`. A bare `docker compose` lacks the rendered files and the
  `PEYTO_SECRET_*` variables, so it fails on the unset variables or addresses another project.
  `PEYTO_SECRETS=keychain` also lets a process on your machine resolve `NAME_SECRET` references
  from the same store.
- **`--store file`** keeps the phase 1 layout (one file per secret in `./secrets`) for CI and
  headless machines.
- **Paths and port.** A relative `secrets.dir` or `--dir` is relative to `--root` (default: the
  current directory), the same rule `peyto-deploy` uses. Without `--https-port` or a deployment
  file, the HTTPS port is `$PEYTO_HTTPS_PORT`, then 8443.
- **What `exec` exports.** Only the secrets the compose overlay maps, never the CA key or the demo
  passwords and hashes. An empty `alert_webhook` is passed as one newline, because Compose writes
  no file for an empty value and the monitor reads the file; the newline reads back as no webhook.
- **Item size.** A Windows Credential Manager item holds about 1280 characters (2560 bytes of
  UTF-16). `dex_config` does not fit, so it is never stored in the keychain: `exec` and
  `peyto-deploy compose` build it from `dex_client_secret`, the demo hashes and the deployment's
  HTTPS port. Every other item is shorter.

What "no plaintext" covers is the repository and `secrets/`. The container environment and the
writable layer, including the `/run/secrets` copies Compose writes for environment-sourced
secrets, live on Docker's VM disk (Docker Desktop), which this does not cover.

## Database roles and TLS

### Role passwords

`peyto-migrate ... --set-passwords ROLE [ROLE ...]` runs `ALTER ROLE ROLE PASSWORD ...` after the
migrations, in one transaction, for each listed role. The password of `ROLE` comes from
`PEYTO_ROLE_PASSWORD_<ROLE in upper case>`, so `PEYTO_ROLE_PASSWORD_API_ROLE_FILE=/run/secrets/x`
works. A listed role without a variable, or a role that does not exist, exits 2 before anything
changes; the message names the role and the variable and never a password. Run it once per
cluster with that cluster's roles:

- app database: `api_role exp_role inf_role monitor_role serve_role console_role mlflow_role`
- features database: `feature_reader feature_loader feast feast_worker feast_serve`

`mlflow_role` is the login MLflow uses on its own `mlflow` database (it owns that database; it has
no access to the application database). Tables a stack created earlier as the superuser keep their
owner.

`POSTGRES_PASSWORD` and `POSTGRES_PASSWORD_FILE` only take effect on a fresh data volume, as does
`deploy/postgres-init.sql`. On an existing volume change the superuser password with `ALTER ROLE`.

### TLS and authentication

In the overlay `postgres`, `feast-db` and `marquez-db` run with `POSTGRES_PASSWORD_FILE`, no
`POSTGRES_HOST_AUTH_METHOD`, `--auth-host=scram-sha-256` and TLS on, under
`deploy/postgres/pg_hba.conf`: `hostssl ... scram-sha-256` only. A TCP connection without TLS is
rejected, there is no trust line, and the postgres OS user uses `peer` on the local socket, which
the image's init scripts need. The connection is encrypted but the server is not verified: clients
use `sslmode=require`.

Compose ignores `uid`, `gid` and `mode` on file secrets, and Postgres refuses a private key that is
readable by others and not owned by its own user. `deploy/postgres/entrypoint.sh` therefore copies
`<service>.key`, `.crt` and `ca.crt` to a private directory, gives them to the postgres user with
mode 0600 and then starts the official entrypoint with `-c ssl=on -c ssl_cert_file=...`.

`migrate` runs `peyto-migrate --set-passwords` for the roles of each cluster, reading
`PEYTO_ROLE_PASSWORD_<ROLE>_FILE` and both superuser DSNs from `PEYTO_MIGRATE_APP_DSN_FILE` and
`PEYTO_MIGRATE_FEATURES_DSN_FILE` (no shell expansion). Everything that logs in as one of those
roles waits for `migrate` to complete.

The live check proves the rejections: a TCP login without TLS, without a password and with a wrong
password fails, a TLS login with the right password works, and the local socket needs a password
(Live checks and the cloud smoke).

## API keys

### First admin key

`peyto-api bootstrap-key` registers the key in `PEYTO_BOOTSTRAP_KEY` (so `PEYTO_BOOTSTRAP_KEY_FILE`
works) as an API key for `PEYTO_BOOTSTRAP_PRINCIPAL` (default `admin`) with the `admin` role, so a
deployment can start with a key that came from its secrets. The value must be `pk_` followed by 64
lowercase hex digits (what `create-key` issues; `openssl rand -hex 32` makes the digits). Only the
sha256 is stored. It connects with `--dsn`, `PEYTO_BOOTSTRAP_DSN` or `PEYTO_MIGRATE_APP_DSN`,
which must be a superuser: `core.register_api_key` is executable by no login role, so the API's own
role cannot register a key of its choosing. Running it again with the same key is a no-op. A key
that is already stored with other roles or a different principal, or that was revoked or has
expired, exits 2 (an expired key needs a new bootstrap secret or a rotation), as
does a missing or malformed value. The key is never printed.

### Expiry and rotation

A key can have an `expires_at`; from then on the API and serve answer 401 for it, as for an
unknown key (serve checks the expiry on every request, even for a principal it has cached).
`POST /v1/keys` takes an optional `expires_in` such as `"24h"` or `"30d"` (positive, same format as
the other durations) and returns the `expires_at`; without it the key does not expire.

`peyto-api rotate-key --principal P --grace 24h [--expires-in 30d] [--roles R1,R2] [--dsn DSN]`
(DSN default `PEYTO_API_DSN`) creates a new key for `P`, prints it once on stdout, and sets every
other active key of `P` to expire after the grace period. An expiry that is already earlier is kept,
so rotating twice never lengthens the old key's life. Both keys work during the grace period. The
new key lives as long as the principal's newest active key was meant to (its `expires_at` minus
`created_at`; no expiry if it had none) unless `--expires-in` sets another lifetime. Its roles are
the ones shared by all active keys of `P`; if they differ, the command exits 2 naming the principal
and you must pass `--roles` to say which roles the new key gets. A principal with no active key
exits 2. Empty roles are rejected everywhere (`create-key`, `bootstrap-key`, `--roles`).

### Revoking keys and bootstrap rotation

`peyto-api list-keys [--principal P] [--dsn DSN]` prints one line per stored key: the first 12 hex
digits of its sha256 (the key id), its state (`active`, `expired`, `revoked`), principal, roles,
end time and a `bootstrap` flag. The key itself is not stored and never shown. To find the id of a
key you hold, hash it without a trailing newline: `printf %s "$KEY" | sha256sum`.

`peyto-api revoke-key ID [--grace 24h | --at 2026-12-20T00:00:00Z] [--force] [--dsn DSN]` (DSN
default `PEYTO_API_DSN`) ends a key. `ID` is the sha256 hex or a prefix of at least 8 digits; an
unknown or ambiguous prefix and a key that already ended exit 2. Without `--grace` or `--at` the
key is revoked at once (`revoked_at`); with one it keeps working until then (`expires_at`; an
earlier end it already had is never moved later). The API answers 401 for it at once. `serve`
caches a key's principal (`PRINCIPAL_TTL_S`, 5 seconds), but every revoke, timed end, rotation and
bootstrap supersede sends a Postgres notification on `peyto_api_keys` and each serve replica evicts
the key at once (within about a second); the 5 seconds only cover a notification that was missed
while the replica's listener connection was down (it clears its cache when it reconnects). The row stays, and `core.api_key_events` records the action,
the key's sha256 and principal, the actor (`cli:<user>`, or `api:<principal>` for `DELETE /v1/keys/ID`) and the
time. `revoke-key` refuses to end an admin key when no other admin key would stay active: another
admin key counts only if it never ends, or ends later and has no end set by a revoke or a
bootstrap, so scheduling one admin key and then revoking the other is refused too, unless
`--force`. Admin revocations are serialised, so two at once cannot both pass.

`bootstrap-key` marks the keys it stores. When it stores a new key for a principal, every other
active bootstrap key of that principal ends after `--grace` (default `$PEYTO_BOOTSTRAP_GRACE`, else
`24h`), each with a `bootstrap_supersede` event; an earlier end already set is never moved later, and
running the same secret again does nothing apart from marking it. Keys of other principals, and keys made with `create-key` or the API,
are untouched. Keys bootstrapped before this feature carry no mark: run `bootstrap-key` once with
the current secrets before the first `init --force`, which marks them (registering the same secret
again marks it), or end them by hand with `list-keys` and `revoke-key --grace`.

**Upgrading to audit-based champions.** The champion is the latest DONE row of `core.promotions`, not
MLflow's alias. After upgrading a deployment that already promoted models, run
`peyto-api backfill-champions` once before relying on serve or the workers; a model without an
audited champion has no champion until then (`docs/security-limits.md`).

A bootstrap key has no expiry of its own (`list-keys` shows `ends=-` and the `bootstrap` flag), so
its secret is as long-lived as the file or secret-store entry that holds it. A default lifetime
would lock the platform out when it ran out, because the same secret cannot be registered again
once it has expired. Treat it as a bootstrap credential: after the first sign-in, create named
keys (`create-key` or `POST /v1/keys`, with `--expires-in` where it fits), hand the humans SSO, and
rotate the bootstrap secret on a schedule as described next. The API refuses a key that is not
`pk_` plus 64 lowercase hex digits, so a weak or short bootstrap value is rejected at registration.

Request bodies to the API are limited to `PEYTO_API_MAX_BODY_BYTES` (default 1048576, 413 above
it) and the interactive docs can be switched off with `PEYTO_API_DOCS=off` (default `on`; hides
`/docs`, `/redoc` and `/openapi.json`). The Caddy and AWS front doors do not route those three
paths at all. Set the Caddy and load balancer limits at or below the same
size.

Rotation with the compose overlay: `peyto-secrets init --force`, run the `bootstrap-key` one-shot
again, restart `scheduler` and any client of the admin key, then (optionally, to end the old keys
before the grace) `exec api peyto-api revoke-key ID`. After the grace, the old keys get 401.

### Keys in the overlay

The one-shot `bootstrap-key` registers `bootstrap_admin_key` (role `admin`, principal `admin`) and
`scheduler_api_key` (role `service`, principal `scheduler`) after `migrate`, as the superuser. The
scheduler gets only the `service` key, through `PEYTO_SCHEDULER_KEY_FILE` (read once at start:
after rotating it, restart the scheduler), never the admin key. Clients outside the stack call the
API through Caddy with the admin key from the secret file and create further keys with
`POST /v1/keys`. Rotate inside the stack with
`docker compose -p peyto-cloud -f compose.yaml -f compose.cloud.yaml exec api peyto-api rotate-key
--principal P --grace 24h`. The cloud smoke test exercises expiry and rotation with short times
(Live checks and the cloud smoke).

## Front door and replicas

`caddy` (`caddy:2.10.2-alpine`, `deploy/caddy/Caddyfile`) is the only service with host ports; it
sits on `edge` and on `app`, where it also answers to the name `peyto.localhost`. `api`, `serve`,
`console` and `mlflow` publish nothing.

| URL | Goes to |
|---|---|
| `https://peyto.localhost:8443/v1/online/*` | `serve` (2 replicas) |
| `https://peyto.localhost:8443/v1/*`, `/healthz` | `api` (2 replicas) |
| `https://peyto.localhost:8443/oauth2/*` | `oauth2-proxy` (login flow) |
| `https://peyto.localhost:8443/dex/*` | `dex` (identity provider) |
| `https://peyto.localhost:8443/` (anything else), after login | `console` |
| `https://peyto.localhost:8443/mlflow/`, after login | `mlflow` (UI, REST and artifact proxy) |

The routing is by path on one name, because the console already owns `/` and the API and serve
paths do not overlap (`/v1/online` is serve's). MLflow runs with `--static-prefix /mlflow` and
sits under that path (Artifacts). The only host port is `PEYTO_HTTPS_PORT` (default
8443). Caddy listens on the same HTTPS number inside the network, so
`https://peyto.localhost:<port>` also works from the containers, which is how oauth2-proxy
reaches Dex.

- **Replicas:** `api` and `serve` have `deploy.replicas: 2`. Caddy resolves the service name
  through Docker DNS (`dynamic a`, refreshed every 5 s), rotates over the addresses
  (`lb_policy round_robin`) and probes `GET /healthz` every 3 s. The scheduler
  reaches `api` by the same name and gets Docker's own rotation. Every response of both apps carries
  `X-Peyto-Instance: <container hostname>`, so `curl -sI` a few times shows the spread. The
  one-shot jobs, the workers, the monitor and the scheduler stay single.
- **TLS:** Caddy serves a certificate for `peyto.localhost` that `peyto-secrets` signs with the
  local CA (`secrets/ca.crt`, the same CA that signs the database certificates); browsers resolve
  `*.localhost` to the loopback address. Trust the CA once, or pass it to curl:
  `curl --cacert secrets/ca.crt https://peyto.localhost:8443/healthz`. oauth2-proxy gets the same
  file as `--provider-ca-file`, because it fetches Dex's discovery document through Caddy.
- **Sign-in:** the console and MLflow are behind oauth2-proxy (Single sign-on). The API and serve
  are not: they keep their `X-API-Key` authentication and need no browser login.
- **Checks:** `caddy validate` of the file is part of the step's verification
  (`docker run --rm -v "$PWD/deploy/caddy/Caddyfile:/etc/caddy/Caddyfile:ro" caddy:2.10.2-alpine
  caddy validate --config /etc/caddy/Caddyfile`; the Caddyfile reads `PEYTO_HTTPS_PORT`, and the
  certificate files must be mounted at `/run/secrets/caddy.crt` and `.key`).

## Single sign-on (Dex and oauth2-proxy)

The console and MLflow sit behind a login. Caddy's `forward_auth` asks `oauth2-proxy` about every
request to them; on a 401 Caddy hands the request to `/oauth2/start` with the full original URL in `X-Auth-Request-Redirect`, so oauth2-proxy sends the browser to Dex and back to exactly that URL, query string included.

- **Dex** (`ghcr.io/dexidp/dex:v2.46.1`) is the identity provider, with in-memory storage, one
  static client (`peyto`) and static users. Since v2.46 a static password carries `groups`, which
  Dex puts in the ID token when the client asks for the `groups` scope. The whole configuration is
  the secret `dex_config`, written by `peyto-secrets`. Dex restarts with empty sessions, so
  everyone signs in again after a restart.
- **oauth2-proxy** (`quay.io/oauth2-proxy/oauth2-proxy:v7.15.6`) runs in auth-only mode with
  `--reverse-proxy`, `--set-xauthrequest`, `--cookie-secure`, `--provider-ca-file` and the issuer
  `https://peyto.localhost:<port>/dex`. `--approval-prompt=auto` replaces its default `force`, which
  would make Dex ask for consent on every login. The client and cookie secrets are read from
  `/run/secrets` by `--client-secret-file` and `--cookie-secret-file`; no secret is an environment
  value or a command argument.
- **Caddy** removes any `X-Auth-Request-*` header from the client request, calls
  `oauth2-proxy:4180/oauth2/auth`, and copies the user, email and groups from its answer to the
  request for the console, together with `X-Peyto-Proxy-Secret`, a secret only Caddy and the
  console hold (`secrets/console_proxy_secret`; Caddy reads the file through its `{file.*}`
  placeholder, the console through `PEYTO_CONSOLE_PROXY_TOKEN_FILE`). Caddy also removes any
  client-supplied `X-Peyto-Proxy-Secret`. With `PEYTO_CONSOLE_AUTH=proxy` the console compares it
  in constant time and answers 403 to a request without it, before it reads an identity header.
  The console has no published port but every container on the `data` or `app` network can
  reach it (it needs `data` for its database), so the network alone proves nothing; the secret
  does (docs/console.md, Trusted proxy). `--force` rotates it; restart `caddy` and `console`.
- **One login for the whole site:** MLflow is a path on the same name, so the one session
  cookie covers the console and `/mlflow/`. MLflow redirects to the login and comes back to the
  URL it asked for.
- **`/mlflow/` is for admins only.** MLflow has no authorization of its own, so Caddy answers
  403 unless the `X-Auth-Request-Groups` oauth2-proxy sets contains the group named by
  `PEYTO_MLFLOW_ADMIN_GROUP` (default `peyto-admin`; it must match your console admin group). A
  viewer or approver can use the console but not MLflow. Peyto reads the champion from the
  promotion audit, not from MLflow's `@champion` alias, so moving the alias there changes
  nothing (serve and the workers log a warning). Services on the `app` network still reach
  MLflow without a login; the network is the boundary there.

Demo users (written by `peyto-secrets`; the passwords are in `secrets/demo_password_<user>`
and are for the rehearsal only):

| User (email) | Group | Console role |
| --- | --- | --- |
| `viewer@peyto.localhost` | `peyto-viewer` | viewer |
| `approver@peyto.localhost` | `peyto-approver` | approver |
| `admin@peyto.localhost` | `peyto-admin` | admin |

To log in, trust `secrets/ca.crt` in your browser (or accept the warning), open
`https://peyto.localhost:8443/`, enter the email and the password from the file, for example
`cat secrets/demo_password_admin`. The console header then shows the user and the role. To log out, open
`https://peyto.localhost:8443/oauth2/sign_out`, which ends the oauth2-proxy session.

To add a user, append an entry to `staticPasswords` in `secrets/dex_config` and restart Dex
(`docker compose -p peyto-cloud -f compose.yaml -f compose.cloud.yaml restart dex`):

```yaml
  - email: "grace@peyto.localhost"
    username: "grace"
    userID: "peyto-demo-grace"
    hash: "<bcrypt hash>"
    groups: ["peyto-approver"]
```

Create the hash with `htpasswd -bnBC 10 "" 'the-password' | tr -d ':\n'` or with
`uv run python -c "import bcrypt, getpass; print(bcrypt.hashpw(getpass.getpass().encode(), bcrypt.gensalt(10)).decode())"`.
Re-running `peyto-secrets init --store file` keeps the file unless the issuer port changes, and then rewrites it
from the three demo users, so keep extra users in a copy. Group names that differ from the
defaults need `PEYTO_CONSOLE_VIEWER_GROUPS`, `..._APPROVER_GROUPS` and `..._ADMIN_GROUPS` on the
console service. For a real identity provider, replace Dex's static users with a connector
(`oidc`, `ldap`, `github` and so on) or point `--oidc-issuer-url` at your provider and keep the
`groups` claim.

## Artifacts (MinIO and MLflow under /mlflow)

- **Where artifacts live:** `minio` (`pgsty/minio`, a pinned release tag) keeps them in the volume
  `miniodata`. It is on the `data` network only and publishes no port. Its root login is read by
  MinIO from the secret files `minio_root_user` and `minio_root_password`
  (`MINIO_ROOT_USER_FILE` and `MINIO_ROOT_PASSWORD_FILE`); only `minio` and `minio-init` hold them.
  The official `minio/minio` images are no longer published, so the overlay uses the maintained
  `pgsty` build of the same server. Both `pgsty/minio` and `pgsty/mc` are pinned by digest
  (`image: name:tag@sha256:...`), so a re-pushed tag cannot change what runs; bump the tag and the
  digest together (`docker buildx imagetools inspect <image>:<tag>`), or pin a vendor image you
  prefer.
- **A bucket-scoped login for MLflow:** the one-shot `minio-init` (`pgsty/mc`) creates the
  `mlflow` bucket, then the MinIO user `minio_mlflow_user` with the policy
  `deploy/minio/mlflow-policy.json` (list the bucket, read, write and delete its objects, nothing
  else) and attaches it. It is idempotent. Its shell builds the `mc` connection from the root secret
  files, so the root credentials are not an argument or a configured environment value; the new
  user's secret is an argument of `mc admin user add` for the life of that one-shot container.
  MLflow gets the new login only, through `minio_aws_credentials`, so it cannot create buckets or
  administer MinIO and never holds the root account.
- **Artifacts go through MLflow:** the server runs with `--artifacts-destination s3://mlflow` and
  `--serve-artifacts`, so uploads and downloads are proxied by MLflow. Peyto's registry
  (`MlflowRegistry`) logs runs and models with `MlflowClient` and creates its experiment without
  an artifact location, so it uses the proxy: `api`, `serve`, the workers and the monitor need
  only `MLFLOW_TRACKING_URI` and no S3 credentials. Only `mlflow` mounts
  `minio_aws_credentials` (the bucket-scoped login) (read through `AWS_SHARED_CREDENTIALS_FILE`) and sets
  `MLFLOW_S3_ENDPOINT_URL=http://minio:9000`. The image has `boto3`. The dev stack is unchanged
  and keeps a local artifact directory.
- **`--static-prefix /mlflow` is used.** MLflow 3.18 works under it: the UI (its script and CSS
  paths are relative), the REST API, `/mlflow/health` and the artifact proxy all answer under
  `/mlflow`, so Caddy forwards the path unchanged behind the same `import sso` as the console.
  The separate `:5000` site, its host port and `PEYTO_MLFLOW_PORT` are gone. Caddy passes the
  real `Host` on, and `--allowed-hosts` lists `peyto.localhost:<PEYTO_HTTPS_PORT>` and
  `peyto.localhost` next to the internal names.
  `/mlflow` redirects to `/mlflow/`.
- **Browser origin:** MLflow rejects a request whose `Origin` header it does not know with
  `403 Cross-origin request blocked`, and the UI's POSTs carry the public origin. The command
  therefore lists `--cors-allowed-origins https://peyto.localhost:<PEYTO_HTTPS_PORT>`. Clients
  inside the network send no `Origin` and are not affected.
- **Internal clients:** `MLFLOW_TRACKING_URI=http://mlflow:5000/mlflow` on `api`, `serve`,
  `worker-exp`, `worker-inf` and `monitor`, on the `app` network, without SSO. From a browser the
  address is `https://peyto.localhost:8443/mlflow/`, after the login.

## Data loading

`peyto-load --dataset D --file obs.parquet|obs.csv --loaded-at T [--target postgres|feast]` loads
observations as `feature_loader` through `PEYTO_FEATURES_LOADER_DSN` (also `_FILE`/`_SECRET`). It
wraps `load_observations` (target `postgres`, table `features.observations`, keyed by the dataset)
and `load_feast_observations` (target `feast`, table `features.target_values`, which has no
dataset: `--dataset` is ignored there). The target defaults to `PEYTO_FEATURE_SOURCE`, else
`postgres`. The command exits 2 on a bad file or configuration; the load is one transaction.

The ingestion contract: columns `series_id` (text), `ds` (the period start; timestamps without a
zone are UTC) and `y` (numeric), none empty, and optionally `event_timestamp`, the time the value
became known. Rows without one get `--loaded-at` (ISO-8601, naive means UTC). A series may not
repeat a `ds` with the same knowledge time; a correction is a row with a later one. For the Feast
target, keep the knowledge time within `PEYTO_MATERIALIZE_OVERLAP` of the commit time (see Feature store).

### In the overlay

The databases are on the internal `data` network and publish no port, so loading is a one-off
task on that network, not an `exec` into a running service:

```sh
docker compose -p peyto-cloud -f compose.yaml -f compose.cloud.yaml run --rm --no-deps -T \
  -v "$PWD/data:/data:ro" peyto-load --target feast --dataset target_values \
  --file /data/obs.parquet --loaded-at 2026-12-09T12:00:00Z
```

`peyto-load` is the overlay's `tools` profile service. It holds one secret, `dsn_features_loader`
(login `feature_loader`, `sslmode=require`), and nothing else. The Feast target feeds the workers;
the `postgres` target fills `features.observations`, which `PostgresFeatureSource` and the SDK read
with `feature_reader`.

### Reading with the SDK

`sdk-client` is a second `tools` service for the read side. It has the image (and so the `peyto`
package), sits on the `data` network and holds only `dsn_features_reader` (login `feature_reader`:
read-only on the feature tables). Pipe a script into it, for example
`scripts/cloud_history_probe.py`, which calls `peyto.experiment.build_inputs`:

```sh
docker compose -p peyto-cloud -f compose.yaml -f compose.cloud.yaml run --rm --no-deps -T \
  sdk-client "$SPEC_YAML" 2026-12-09T11:50:00+00:00 2026-12-09T12:00:00+00:00 \
  < scripts/cloud_history_probe.py
```

The cloud smoke test runs it for the smoke spec and compares its digest with the one `worker-exp`
computes through Feast: the SDK sees the same history the worker trains on. This is a container
on the data network, because the databases publish nothing to the host. Access from a workstation
will come with I-31 (`peyto.connect(url, ...)`: feature history, specs and model registration
through the API behind Caddy, with no database, registry or storage credential on the client).

## Live checks and the cloud smoke

### Dev smoke test

Brings up every service in its own container, pushes one forecast through them (spec, observations
in the feature store, backtest, train, promote, then a materialize and predict chain whose predict
resolves the champion) and checks that the API, serve and the console agree, then that Marquez holds
a completed run for the spec's backtest, train, predict and promote jobs. At the end it creates the
scheduler's `service` key, writes it into the `scheduler` container and waits for the scheduler's
first fired chain. It prints a PASS/FAIL line per service.

```sh
PEYTO_SERVE_SPECS=smoke_10m docker compose -p peyto-smoke --profile serve up -d --build
uv run python scripts/compose_smoke.py        # or: uv run pytest -m compose tests/smoke
docker compose -p peyto-smoke --profile serve down -v
```

serve starts before the spec exists and loads the champion on its next refresh (at most
`PEYTO_SERVE_REFRESH_SECONDS`, 60 s), so the test waits for `/readyz`. The first admin key comes
from `docker compose exec api peyto-api create-key --principal NAME --roles admin`, and the
observations are loaded by a script run in the `api` container as `feature_loader`, because
neither Postgres publishes a host port. Set `PEYTO_SMOKE_PROJECT` and `PEYTO_SMOKE_*_URL`
(`PEYTO_SMOKE_MARQUEZ_URL` defaults to `http://127.0.0.1:5002`) to test another project or host
ports.

### Cloud live check

`uv run python scripts/cloud_check.py` starts the databases, `migrate`, `bootstrap-key`, `caddy`,
`dex`, `oauth2-proxy`, `minio`, `minio-init`, `mlflow` and `worker-exp` (with what they wait for)
as project `peyto-cloudcheck` on port 18443 with throw-away secrets and asserts that both one-shots exit 0, that a TCP login without TLS or without a password
is rejected, that a TLS login with the right password works, and that the local socket needs a
password. It then talks to Caddy only (port 18443, with `secrets/ca.crt` as the trust
root). Only caddy publishes ports, and only on 127.0.0.1. The API and serve answer without SSO,
and repeated requests to them each show two distinct `X-Peyto-Instance` values. An unauthenticated
request to the console or MLflow is redirected to `/oauth2/start` and on to Dex. A scripted login
(Dex's form, with a session that follows the redirects) reaches the console as the viewer, the
approver and the admin, each with its own role. Forged `X-Auth-Request-*` headers change nothing, including headers sent straight to
`console:8002` from the `api` container without the proxy secret (403), and the same login opens MLflow under `/mlflow/`, where a REST POST with the browser's origin
and the UI script both work. No secret appears in the Dex and oauth2-proxy command, environment
or logs. For artifacts, `scripts/cloud_register_probe.py` runs inside `worker-exp` (no storage
credentials there; it fails if it finds any) and registers a model through peyto's own MLflow
registry and loads it back. The check then lists the `mlflow` bucket with `mc` in a one-off
container and expects the model files. MinIO has no host port and is only on the `data` network. The login MLflow uses for MinIO lists
its bucket but cannot create a bucket or administer MinIO, and the `mlflow` container has no root
credential. No database or MinIO secret value appears in the command, environment, process list or logs of
`mlflow` and `minio`, and `api` and the worker hold no MinIO value or `AWS_*` variable. The script
removes everything with `down -v`.

`--store file` (the default, for CI) keeps the throw-away secrets as files in a temporary folder
and also asserts that no secret value appears in the output of `docker compose config` or in the
`docker inspect` of any container. `--store keychain` keeps them in a throw-away keychain service
(`peyto/peyto-cloudcheck-<pid>`, deleted at the end), starts the stack through the same rendered
files and `PEYTO_SECRET_*` environment that `peyto-deploy compose` uses, and then also scans every
file under the repository for a secret value and checks that `secrets/` was not created or touched.
The guarantee is the repository and `secrets/`. Docker's own VM disk, with the container
environment and the writable layer, is outside it.
`tests/unit/test_compose_cloud_file.py` checks the rendered config (no plaintext secrets, no
database ports, internal networks, `_FILE` DSNs everywhere, the SSO flags) and
`tests/unit/test_compose_port_binding.py` that every published port names a host address.

### Cloud smoke test

`uv run python scripts/compose_smoke.py --cloud` runs the pipeline of the dev smoke test against
the overlay, as project `peyto-cloud` on port 18443 (so a dev stack does not clash), and removes
everything with `down -v` at the end (`--keep` leaves it up). It generates throw-away secrets,
starts the whole overlay and then, through Caddy only (`https://peyto.localhost:18443`, resolved
to 127.0.0.1, certificate verified strictly against `ca.crt`):

- uses the bootstrap secret as the admin key, creates the other keys with `POST /v1/keys`, and
  checks that an unknown key gets 401;
- registers the smoke spec and loads observations with `peyto-load` as one-off
  `docker compose run --rm` tasks (Data loading);
- compares the history `build_inputs` returns for the `feature_reader` login inside the
  `sdk-client` container with the history `worker-exp` reads through Feast;
- runs backtest, train, promote, then a materialize and predict chain, reads the published
  forecast and checks that the online forecast through Caddy equals it;
- checks a completed Marquez run for the backtest, train, predict and promote jobs (read from
  inside the stack: Marquez publishes no port);
- checks that a key created with `expires_in` works and then gets 401, and that `rotate-key` gives
  a new key that works while the old one works for the grace period (15 s) and then gets 401;
- logs in through Dex as the admin demo user and reads the console pages of the spec and
  `/mlflow/health`;
- runs a one-off tick in the running `scheduler` container, `exec scheduler peyto-scheduler --api
  http://api:8000 --once` (the daemon's tick is one hour so it cannot race the flow; the one-off
  call needs `--api` because the daemon gets it from its command line), and checks that it fired a
  chain with the scheduler's own `service` key.

It prints a PASS/FAIL line per service and exits non-zero on a failure. With
`PEYTO_SMOKE_CLOUD=1`, `uv run pytest -m compose tests/smoke` runs it too. One stack at a time:
stop the dev stack's tests before it, and run only one of the live check and the smoke test.

## Production notes

- **Passwords and TLS:** the dev stack trusts every login (`POSTGRES_HOST_AUTH_METHOD=trust`).
  In production set a password for every login role (`peyto-migrate --set-passwords`, or your
  platform's own mechanism), keep the databases on private networks, require TLS and, with a
  managed database, `sslmode=verify-full` against the provider's CA.
- **Secrets:** use the cloud secret managers (`PEYTO_SECRETS=aws|azure|gcp`, see Resolving
  secrets), not files on a host. Secrets are resolved once at start, so a rotation needs a restart.
- **Images:** pin everything by digest, as the overlay does for MinIO. The MLflow image is built
  with its drivers (`psycopg2-binary`, `boto3`), so nothing is installed at start; keep
  `MLFLOW_VERSION` equal to the locked client.
- **The first key:** register it from a secret (`bootstrap-key`), give humans SSO and machines
  keys with an `expires_in`, and rotate with `rotate-key`.
- **Front door:** replace Dex's static users with your identity provider, publish only the front
  door, and keep `PEYTO_BIND_ADDR` on loopback unless a load balancer in front needs more.
- **Managed services:** a managed Postgres needs migrations run as a non-superuser admin
  (`peyto-migrate --managed`), and S3 replaces MinIO. The AWS target does both, see
  [deploy-aws.md](deploy-aws.md).

## Troubleshooting

- **`docker compose` rejects `!reset` or `!override`.** The overlay needs Compose 2.24.4 or newer
  (`docker compose version`).
- **Postgres logins fail or TLS is refused after a change.** The passwords, certificates and the
  Marquez role are applied only when a database initialises an empty volume. Start over with
  `docker compose -p peyto-cloud -f compose.yaml -f compose.cloud.yaml down -v`. Never reuse the
  dev stack's volumes.
- **`password authentication failed` right after `up`.** Passwords are set by `migrate`; services
  wait for it, so look at `docker compose logs migrate` (a missing `PEYTO_ROLE_PASSWORD_*` names
  the role).
- **A service exits with exit code 2 and names a variable.** A `_FILE` or `_SECRET` variable could
  not be resolved, or a plain value was set next to it (Resolving secrets). The message never
  prints a value.
- **The browser warns about the certificate.** Trust `secrets/ca.crt`; `peyto.localhost` resolves
  to the loopback address by itself. With another port, run `peyto-secrets init --store file`
  again with `--https-port`, because the Dex issuer carries it.
- **The login loops or Dex shows an error.** Dex keeps sessions in memory, so a restart signs
  everyone out. The port in `PEYTO_HTTPS_PORT` must be the one in `secrets/dex_config`.
- **`403 Cross-origin request blocked` from MLflow.** The request's `Origin` is not the public one;
  the command lists `https://peyto.localhost:<PEYTO_HTTPS_PORT>`.
- **MinIO or MLflow cannot start.** `minio-init` must complete first (`docker compose logs
  minio-init`). An image that cannot be pulled by digest needs a mirror or a new pin.
- **`serve` answers 503 for a new spec.** It loads a champion on its next refresh, at most
  `PEYTO_SERVE_REFRESH_SECONDS` (60 s) after the spec has one.
- **The API answers 401 to the admin key.** An expired key is rejected. A bootstrap key that
  expired needs a new `bootstrap_admin_key` or a rotation.
- **`bootstrap-key` exits 2 with "already registered differently".** The stored key has other roles
  or a different principal, or was revoked. Use a new secret.
- **Port 18443 or 8443 is taken.** Set `PEYTO_HTTPS_PORT` and run `peyto-secrets init --store file` again to rewrite `dex_config`
  (the keychain store derives it at use, so it follows `front_door.https_port` by itself).
- **The smoke test cannot reach Docker bind mounts.** Make sure the temporary directory is shared
  with Docker Desktop.
