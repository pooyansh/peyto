# peyto

A model-agnostic forecasting platform: any cadence, pluggable models, controlled runs.

Register a **spec**. It holds your series, a time grid (every 10 minutes, daily, market days, session bars, or your own plugin), a data lag and run rules. peyto derives origins, targets, deadlines and schedules from it. Models are plugins that must pass a behavioural conformance gate. A Postgres job queue with fenced leases runs them. Forecasts publish exactly once per (spec, origin). A model reaches production only by promotion through a gate.

> **Status: early development.** The foundations are built:
> - time model and model contracts
> - job queue
> - exactly-once publishing
> - model registry and promotion
> - recursive forecasting
>
> The spec and HTTP API layer is in progress. Workers, the feature store, online serving, monitoring and scheduling come next. Nothing is production-ready yet.

## Architecture

![v0 architecture](docs/architecture.svg)

One Postgres, three queues, no broker. Experimentation (train/backtest) and inference (predict/serve) never share a write path. The only bridge between them is promoting a model version to `@champion` through the gate. Full design: [docs/forecast_platform_v0.html](docs/forecast_platform_v0.html).

## Core ideas

- **Time is user-defined.**
  - A `TimeGrid` of half-open periods decides origins (`end + data_lag ≤ scheduled_at`), targets, deadlines and maturity. The same rules work for 10-minute bars and market days.
  - Scheduler ticks collapse per origin.
  - A forecast gap (`horizon: {steps, gap}`) is rolled through but not published.
- **Models are plugins.**
  - Any class satisfying the `Forecaster` protocol (fit / predict / save / load, Arrow in/out) registers through the `peyto.models` entry point.
  - It must pass the conformance gate: seven behavioural checks, sized from the plugin's declared capabilities.
  - `seasonal_naive` is the benchmark. `ar_recursive` is the reference recursive model, built on a shared in-memory roll-through base.
- **Runs are controlled.**
  - Fenced leases (`worker_id`, `attempt`), heartbeats and reaping.
  - Retries with deferrals, and dependency ordering across queues.
  - Exactly-once publishing through a `(spec, origin)` ledger.
- **Promotion is gated and audited.**
  - Versions live in a swappable registry: MLflow, or the filesystem for tests.
  - A seven-check gate covers evidence, benchmark skill, comparison with the champion, event windows, calibration, loadability and approval.
  - Every alias move is audited in Postgres, with crash recovery and one-step rollback.
- **Isolation is per spec.** Two models forecasting the same series never conflict: keys, partitions, feature tables and champion aliases are all spec-scoped.

## Status

| Milestone | Scope | State |
|---|---|---|
| M0 | Scaffold: Python 3.12, uv, strict typing and linting | ✅ done |
| M1 | Time grid, model contracts, `seasonal_naive`, plugin discovery, conformance gate | ✅ done |
| M2 | Postgres job queue: fenced leases, chains, tick collapse, deferrals | ✅ done |
| M3 | Exactly-once publishing: ledger, range partitions, publisher functions | ✅ done |
| M5 | Model registry (filesystem + MLflow), promotion gate, promotion/rollback audit | ✅ done |
| — | Recursive strategy: roll-through base, `ar_recursive`, gap-consistency check | ✅ done |
| M4 | Specs (validation, time block) and the HTTP control-plane API | 🚧 in progress |
| M6 | Workers and the first end-to-end slice: backtest → train → promote → predict → publish | 📋 next |
| M7 | Feature store: point-in-time offline reads, online store, materialization, events | 📋 planned |
| M8 | Online serving: champion hot-swap, origin rule, stale-history handling | 📋 planned |
| M9 | Monitoring and health: relative deadlines, accuracy on matured periods, alerts | 📋 planned |
| M10 | Scheduler (cron tick or Prefect) and OpenLineage, end-to-end CI on `docker compose up` | 📋 planned |

### Open design decisions

- **Quantile model.** Support any quantile level, not only whole percents, so a 95% interval (2.5 % / 97.5 %) works. Plugins would declare which levels they can produce and whether they need them at training time. Point-only models would get intervals through a residual/conformal wrapper. Published forecasts would store any number of levels.
- **Health tooling.** Which monitoring stack collects and alerts on the health signals (see the design doc's Health tab).

## Development

Python 3.12 + [uv](https://docs.astral.sh/uv/). Docker is needed for integration tests only.

```bash
uv sync
uv run pytest -m "not integration"   # unit suite, no Docker needed
uv run pytest -m integration         # Postgres 16 via testcontainers, MLflow on SQLite
uv run ruff check . && uv run ruff format --check . && uv run mypy src
```

MLflow is an optional extra: `uv sync --extra mlflow` (it is already in the dev group).

## Layout

```
src/peyto/timegrid/       periods, grids (fixed / calendar / plugin), origin, run and lag rules
src/peyto/contracts.py    Forecaster protocol, ForecastInputs/Output, capabilities
src/peyto/plugins/        seasonal_naive, recursive base, ar_recursive, entry-point discovery
src/peyto/conformance.py  registration gate (seven behavioural checks)
src/peyto/jobqueue/       keys, client, leases, chains
src/peyto/publish.py      fenced, exactly-once publishing
src/peyto/partitions.py   partition granularity and rolling-window maintenance
src/peyto/registry/       registry port, filesystem and MLflow adapters, generic loader
src/peyto/promotion/      promotion gate and promotion/rollback service
src/peyto/testing/        synthetic inputs and calendar builders for tests
db/migrations/            Postgres roles, queue, publishing and promotion schemas
docs/                     design doc, decisions log, architecture diagram
```

Decisions and deviations: [docs/decisions.md](docs/decisions.md).

## License

Apache License 2.0. See [LICENSE](LICENSE).
