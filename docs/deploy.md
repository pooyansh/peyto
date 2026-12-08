# Deploying the stack

`docker compose up --build` starts: `postgres` (platform, databases `forecast_app` and
`mlflow`), `feast-db` (feature store, own server and volume), a one-shot `migrate`, `mlflow`,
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
| worker-exp | `PEYTO_APP_DSN`, `PEYTO_FEATURES_DSN` | `exp_role`, `feature_reader` |
| worker-inf | `PEYTO_APP_DSN`, `PEYTO_FEATURES_DSN` | `inf_role`, `feature_reader` |
| console | `PEYTO_CONSOLE_DSN` | `console_role` |
| migrate | `PEYTO_MIGRATE_APP_DSN`, `PEYTO_MIGRATE_FEATURES_DSN` | superuser |

Workers never use `api_role`. Loading observations needs `feature_loader` on the feature DB.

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
`feature_reader`, `feature_loader`), put it in that service's DSN, and keep the databases off
public networks. The MLflow service installs `psycopg2-binary` at start for convenience; bake a
pinned image for production.
