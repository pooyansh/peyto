# Deploying the stack

`docker compose up --build` starts: `postgres` (platform, databases `forecast_app` and
`mlflow`), `feast-db` (feature store, own server and volume), a one-shot `migrate`, a one-shot `feast-apply`, `mlflow`,
`api` (:8000), `worker-exp`, `worker-inf` and `console` (:8002). One image serves every peyto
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
| console | `PEYTO_CONSOLE_DSN` | `console_role` |
| feast-apply | `FEAST_PG_*` | `feast` |
| migrate | `PEYTO_MIGRATE_APP_DSN`, `PEYTO_MIGRATE_FEATURES_DSN` | superuser |

Workers never use `api_role`. Loading observations needs `feature_loader` on the feature DB.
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

## Registry settings

The API and both workers read the registry location from the same variables:
`PEYTO_REGISTRY` (`filesystem` or `mlflow`, default `filesystem`), `PEYTO_REGISTRY_ROOT`
(required for `filesystem`), `MLFLOW_TRACKING_URI` (required for `mlflow`) and the optional
`MLFLOW_REGISTRY_URI` and `PEYTO_MLFLOW_ARTIFACT_ROOT`. The inference worker wraps the registry
read-only. The compose stack sets `PEYTO_REGISTRY=mlflow` and
`MLFLOW_TRACKING_URI=http://mlflow:5000` on `api`, `worker-exp` and `worker-inf`.

## Production

The dev stack sets `POSTGRES_HOST_AUTH_METHOD=trust`, so the role logins have no passwords.
In production, remove that, set a password for every login role
(`ALTER ROLE api_role PASSWORD ...`, likewise `exp_role`, `inf_role`, `console_role`,
`feature_reader`, `feature_loader`, `feast`, `feast_worker`), put it in that service's DSN, and keep the databases off
public networks. The MLflow service installs `psycopg2-binary` at start for convenience; bake a
pinned image for production.
