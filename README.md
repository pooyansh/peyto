# peyto

A model-agnostic forecasting platform: any cadence, pluggable models, controlled runs.

Register a **spec** — your series, a time grid (every 10 minutes, daily, market days, session
bars, or your own plugin), a data lag and run rules — and peyto derives origins, targets,
deadlines and schedules from it. Models are plugins behind a behavioral conformance gate;
a Postgres job queue with fenced leases runs them; forecasts publish exactly once per
(spec, origin).

> **Status: early development.** The time model and model contracts are built (M1);
> the job queue is in progress (M2).

## Architecture

![v0 architecture](docs/architecture.svg)

One Postgres, three queues, no broker. Experimentation (train/backtest) and inference
(predict/serve) never share a write path; the only bridge is promoting a model version
to `@champion` through the gate. Full design: [docs/forecast_platform_v0.html](docs/forecast_platform_v0.html).

## Core ideas

- **Time is user-defined.** A `TimeGrid` of half-open periods decides origins
  (`end + data_lag ≤ scheduled_at`), targets, deadlines and maturity — the same rules work
  for 10-minute bars and market days. Scheduler ticks collapse per origin.
- **Models are plugins.** Any class satisfying the `Forecaster` protocol
  (fit / predict / save / load, Arrow in/out) registers via the `peyto.models` entry point
  and must pass the conformance gate. `seasonal_naive` is the reference benchmark.
- **Runs are controlled.** Fenced leases (`worker_id`, `attempt`), heartbeats, reaping,
  retries with deferrals, dependency ordering across queues, and exactly-once publishing
  via a `(spec, origin)` ledger.
- **Isolation is per spec.** Two models forecasting the same series never conflict:
  keys, partitions, feature tables and champion aliases are all spec-scoped.

## Development

Python 3.12 + [uv](https://docs.astral.sh/uv/). Docker is needed for integration tests only.

```bash
uv sync
uv run pytest -m "not integration"   # unit suite, no Docker needed
uv run pytest -m integration         # Postgres 16 via testcontainers
uv run ruff check . && uv run mypy src
```

## Layout

```
src/peyto/timegrid/    periods, grids (fixed/calendar/plugin), origin & run rules
src/peyto/contracts.py Forecaster protocol, ForecastInputs/Output, capabilities
src/peyto/plugins/     seasonal_naive benchmark + entry-point discovery
src/peyto/conformance.py  registration gate (six behavioral checks)
src/peyto/jobqueue/    keys, client, leases, chains (M2, in progress)
db/migrations/         Postgres queue schema and fenced functions
docs/                  design doc, decisions log, architecture diagram
```

Decisions and deviations: [docs/decisions.md](docs/decisions.md).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
