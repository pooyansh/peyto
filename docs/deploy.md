# Deploying the stack

`docker compose up --build` starts: `postgres` (platform, databases `forecast_app` and
`mlflow`), `feast-db` (feature store, own server and volume), a one-shot `migrate`, a one-shot `feast-apply`, `mlflow`,
`api` (:8000), `worker-exp`, `worker-inf`, `monitor` and `console` (:8002); `serve` (:8001) is optional and
starts only with `--profile serve` (see Online serving). One image serves every peyto
service; only the command differs.

## Migrations

`peyto-migrate --dsn DSN --dir migrations|features|PATH` applies `*.sql` in sorted order, one
transaction per file, and records name and sha256 in `public.peyto_schema_migrations`. It is
safe to re-run. If an already applied file was edited it exits 3 and applies nothing further:
add a new migration instead. Exit codes: 0 ok, 1 a file failed, 2 bad config, 3 checksum changed.
The `migrate` service uses a superuser DSN for both databases; run it before upgrading services.

## One DSN per component (STO-3)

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

## Feature store (Feast)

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

## Online serving (serve, :8001)

`peyto-serve` answers `POST /v1/online/forecast` with the registry's `@champion` and the
online store. It needs the same API keys as the API (`X-API-Key`; any role may read, a request
that sets `model_version` needs the `modeler` role). Settings:

| Variable | Meaning |
|---|---|
| `PEYTO_SERVE_DSN` | platform Postgres as `serve_role` (reads keys, specs, calendars and forecasts; inserts `forecast.online_requests`, nothing else) |
| `PEYTO_SERVE_SPECS` | comma-separated spec names to serve (required; the compose file passes it through from the environment) |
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

serve is under the compose profile `serve`: a plain `docker compose up` does not start it (it
exits with status 2 without `PEYTO_SERVE_SPECS`). Start the stack with it using
`PEYTO_SERVE_SPECS=entity_daily docker compose --profile serve up`.

serve keeps a small connection pool to the platform database. API keys are looked up through
it and cached per key for 30 seconds, so a revoked key can still be used for up to 30 seconds.
The request log is written after the response is sent. Specs and their grids are reloaded with
the models every `PEYTO_SERVE_REFRESH_SECONDS`, so a response always pairs one spec version with
its model. `overrides` in the request body are not supported yet and answer 422.


## Monitoring (monitor)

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
| `PEYTO_ALERT_WEBHOOK` | the webhook url `deploy/monitoring.yaml` posts to; empty: alerts are only recorded |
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

## Registry settings

The API, serve, the monitor and both workers read the registry location from the same variables:
`PEYTO_REGISTRY` (`filesystem` or `mlflow`, default `filesystem`), `PEYTO_REGISTRY_ROOT`
(required for `filesystem`), `MLFLOW_TRACKING_URI` (required for `mlflow`) and the optional
`MLFLOW_REGISTRY_URI` and `PEYTO_MLFLOW_ARTIFACT_ROOT`. The inference worker wraps the registry
read-only. The compose stack sets `PEYTO_REGISTRY=mlflow` and
`MLFLOW_TRACKING_URI=http://mlflow:5000` on `api`, `serve`, `worker-exp` and `worker-inf`.

## Smoke-test the stack

Brings up every service in its own container, pushes one forecast through them (spec, observations
in the feature store, backtest, train, promote, materialize, predict) and checks that the API,
serve and the console agree. It prints a PASS/FAIL line per service.

```sh
PEYTO_SERVE_SPECS=smoke_10m docker compose -p peyto-smoke --profile serve up -d --build
uv run python scripts/compose_smoke.py        # or: uv run pytest -m compose tests/smoke
docker compose -p peyto-smoke --profile serve down -v
```

serve starts before the spec exists and loads the champion on its next refresh (at most
`PEYTO_SERVE_REFRESH_SECONDS`, 60 s), so the test waits for `/readyz`. The first admin key comes
from `docker compose exec api peyto-api create-key --principal NAME --roles admin`, and the
observations are loaded by a script run in the `api` container as `feature_loader`, because
neither Postgres publishes a host port. Set `PEYTO_SMOKE_PROJECT` and `PEYTO_SMOKE_*_URL` to
test another project or host ports.

## Retrying a failed official predict

Submitting the same official run again (`POST /v1/runs` with `kind: predict` and the same spec and
origin, as `service` or `admin`) resets the job when it is `FAILED` or `CANCELLED`: same job id,
state back to `PENDING`, a fresh retry budget, and `"reset": true` in the response. A job that is
`PENDING`, `RUNNING` or `SUCCEEDED` is returned unchanged with `"reset": false`. Resending the chain
through `POST /v1/chains` does the same for every failed step of the chain.

## Production

The dev stack sets `POSTGRES_HOST_AUTH_METHOD=trust`, so the role logins have no passwords.
In production, remove that, set a password for every login role
(`ALTER ROLE api_role PASSWORD ...`, likewise `exp_role`, `inf_role`, `console_role`,
`feature_reader`, `feature_loader`, `feast`, `feast_worker`, `feast_serve`, `serve_role`), put it in that service's DSN, and keep the databases off
public networks. The MLflow service installs `psycopg2-binary` at start for convenience; bake a
pinned image for production.
