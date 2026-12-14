# Changelog

All notable changes to peyto are listed here. Versions follow [semantic versioning](https://semver.org/).

## Unreleased

### Added

- `GET /v1/jobs` and `GET /v1/jobs/{id}` include `run_id`, so a client can go from a job to its run's metrics and manifest.

## 0.1.0 (2026-12-14)

The first release, v0 of the design in [docs/forecast_platform_v0.html](docs/forecast_platform_v0.html). Parts of the design that are not built yet carry a v1 tag there.

### Added

- Time grids defined per spec (fixed steps, market and custom calendars, sessions, plugin grids), with the origin, targets, run times, deadlines and maturity derived from them.
- The model contract, the reference plugins `seasonal_naive` and `ar_recursive`, entry-point discovery and the conformance gate.
- A Postgres job queue with fenced leases, chains, retries, deferrals, preemption and worker drain, and exactly-once publishing through a ledger.
- The HTTP API for specs, chains, runs, jobs, models, promotions, schedules, calendars of a spec's grid, monitoring and model images, with API keys and roles.
- A model registry on MLflow or the filesystem, a promotion gate against the seasonal-naive benchmark and the champion with human approval, rollback and audit.
- Workers for backtest, train, predict, materialize and evaluate, reading point-in-time features from Feast on its own Postgres.
- Online serving of the champion, monitoring with accuracy scoring, data and job checks, alerts and decay-triggered retraining, a built-in or Prefect scheduler, and OpenLineage events to Marquez.
- Model images, so a model with its own dependencies trains, backtests and predicts in a container with no network, through the Docker launcher or ECS.
- A read-only web console and an experiment SDK for notebooks.
- Deployment from one `peyto.deploy.yaml` to Docker Compose, a compose cloud rehearsal with single sign-on, or AWS (ECS Fargate, RDS, S3, Cognito) through an OpenTofu module tested offline. Secrets stay in the OS keychain or the cloud's secret manager, and `storage.data_dir` keeps compose data in a host folder.
