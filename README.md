<p align="center">
  <img src="docs/Peyto%20Lake.webp" alt="Peyto Lake" width="100%">
</p>

<h1 align="center">peyto</h1>

<p align="center">
  <b>A model-agnostic forecasting platform: any cadence, pluggable models, controlled runs.</b>
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue">
  <img alt="Status: early development" src="https://img.shields.io/badge/status-early%20development-orange">
</p>

---

Most forecasting code starts as a notebook and ends up as a tangle of cron jobs, ad-hoc tables and "which model is live?" questions. **peyto** is the platform layer underneath: you describe *what* to forecast and *when*, plug in *any* model, and the platform takes care of the time logic, runs, retries, publishing and safe promotion to production.

## How it works

**1. Describe a forecast once, as a spec.**

```yaml
kind: ForecastSpec
metadata: { name: demand_10min }
time:
  timezone: America/Toronto
  grid: { kind: fixed, every: 10m }        # or daily, market days, session bars, your own grid
  data_lag: 2m                              # a period's data is complete 2 minutes after it ends
  runs:
    - { name: live, on: period, steps: [predict], deadline: 5m }
horizon: { steps: 12, gap: 0 }
model:
  plugin: seasonal_naive                    # any registered model plugin
  quantiles: [0.1, 0.5, 0.9]
promotion: { gate: { metric: skill_vs_snaive, min: 0.05, approval: required } }
```

**2. The platform derives the rest.** It works out which period is the latest complete one (the *origin*), which periods to forecast, when each run is due and when it's late. It does this the same way for 10-minute bars and for market days with holidays.

**3. Runs are executed, published once, and promoted safely.**
- **Running:** jobs run from a Postgres queue with fenced leases, so a stalled worker can never publish.
- **Publishing:** each (spec, origin) is published exactly once.
- **Promotion:** a new model version reaches production only by passing a promotion gate. Every change is audited and can be rolled back.

## Questions you'd ask before using it

### Will it scale?

Yes, by adding processes and storage nodes, not by redesigning:

- **More work → more workers.** The API keeps no state, and workers claim jobs with `FOR UPDATE SKIP LOCKED`, so you can run as many as you like per queue without two of them taking the same job.
- **More data → more databases.** Every component gets its own connection string, so the platform database and the feature store can move to separate servers. Forecasts can be sharded by spec and old partitions moved to Parquet, with no code changes.
- **The feature store is kept apart** from the job queue, because heavy point-in-time joins would otherwise slow every claim and heartbeat.
- **The forecast table stays small enough to manage at any cadence.** It is partitioned by spec, then by day or month, so a 10-minute forecast creates about 365 partitions a year, not 52,000.
- **The first limit you'd reach** is the single Postgres queue (not yet benchmarked). The worker sits behind an executor port for that reason, so Kubernetes Jobs, Ray or Databricks can replace the polling worker without changing anything else.

### Can I trust the numbers?

- **No look-ahead.** Every model input is read from the feature store *as of* a point in time, so a backtest at an old origin only sees what was known then. A backtest that leaks the future looks great and fails in production; this rules that out.
- **Training and serving read the same features**, through the same feature definition, so a model never meets inputs in production that differ from those it learned on.
- **Reruns reproduce exactly.** Values are stamped with when they became known, and corrections are added as new rows, never written over. Rerunning a past forecast reads the original inputs, which makes "why did it say that?" answerable.

### What happens when something breaks?

- **A worker crashes or stalls:** its lease expires and another worker picks the job up within about two minutes. The stalled worker can no longer publish: every write is fenced by its lease, so a zombie can't overwrite a live result.
- **Data arrives late:** the run waits and retries with backoff until its deadline, without using up an attempt, then fails loudly and raises an alert. It never quietly forecasts from stale history.
- **Two runs race for the same forecast:** exactly one is published. A ledger keyed on (spec, origin) enforces this in the database, not in application code.
- **A batch fails halfway:** nothing is visible. Results are staged and published in one transaction.

### Can I bring my own model?

Yes. A model is a small class (fit, predict, save, load, with Arrow tables in and out) plus a package entry point. The reason it can stay that small: the platform owns everything else (time, data, runs, publishing). Before a model can be registered it must pass a **conformance gate**: no peeking past the origin, correct output shape, sorted quantiles, a lossless save/load. Plugin bugs are caught at registration, not by a bad forecast in production.

### How does a new model reach production, and how do I undo it?

- **It must earn it.** A new version is backtested and must beat a seasonal-naive benchmark and be no worse than the current champion on the same origins. Then an approver signs off. A model that only looks good on average, or misses every event day, is stopped.
- **Undo is one call.** Rollback moves the champion back, and every promotion and rollback is recorded with who, when and why.
- **Nothing is deleted**, so any past forecast's model can still be loaded and rerun.

### Does it fit my cadence?

Every 10 minutes, daily, market days with holidays, market-hour bars, or your own calendar. You describe the time grid once, and the platform derives everything else from it: which period is the latest complete one, which periods to forecast, when a run is due and when it is late. That's why there is no per-cadence code to get wrong, and a holiday or a DST change is handled in one place.

### Why Postgres and no message broker?

Fewer moving parts. Jobs, results and the audit trail change in the same transactions, so a job can never say "done" while its forecast is missing. There is one system to back up and monitor. A broker can be added behind the same queue interface if a deployment ever needs one.

### What isn't there yet?

The Feast integration, online serving, monitoring and the scheduler are still being built (see [Status](#status)). Quantile levels are currently fixed at 10/50/90.

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="peyto v0 architecture" width="100%">
</p>

The platform Postgres holds specs, jobs, forecasts and the model registry's backend. The feature store runs on its own Postgres server, so heavy point-in-time joins never slow the job queue. Three queues (experiment, inference, monitoring) are served by separate workers that share one image. The full design is in [docs/forecast_platform_v0.html](docs/forecast_platform_v0.html).

## Why feature-store first

No model, worker or notebook reads source tables directly; every input comes through the feature store ([Feast](https://feast.dev)). It is a deliberate constraint, because most forecast failures in production are data failures, not model failures:

- **Leakage** (a backtest that accidentally sees the future) is prevented by point-in-time reads.
- **Training/serving skew** (the model sees different inputs live than in training) is prevented because one feature definition feeds both, and a skew check compares the online and offline stores after each refresh.
- **Unexplainable forecasts** are prevented because every read is as of a recorded moment, so any forecast can be rebuilt from exactly what was known then.
- **Breaking old models** is prevented because feature sets in use are never edited; changes ship as a new version (`_v2`).

The feature store has its own Postgres server, and its offline store can move to Parquet or a warehouse, and its online store to Redis, by configuration.

## Status

peyto is in **early development**: the foundations are built and the end-to-end pipeline is being assembled.

| | Milestone | |
|---|---|---|
| ✅ | Time model, model contracts, conformance gate, `seasonal_naive` and `ar_recursive` | M1 |
| ✅ | Postgres job queue with fenced leases, chains and tick collapse | M2 |
| ✅ | Exactly-once publishing with a (spec, origin) ledger | M3 |
| ✅ | Model registry (filesystem and MLflow), promotion gate and audited rollback | M5 |
| ✅ | Specs with validation and retrain rules, and the HTTP control-plane API (API keys and roles) | M4 |
| ✅ | Lightweight read-only web console | |
| ✅ | Workers and the first end-to-end run: backtest → train → promote → predict → publish | M6 |
| 📋 | Feature store, online serving, monitoring, scheduler and lineage | M7–M10 |

Open design questions: a flexible quantile model (any levels, such as a 95% interval), and the health-monitoring stack.

## Getting started

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). Docker is only needed for the integration tests.

```bash
git clone git@github.com:pooyansh/peyto.git && cd peyto
uv sync

uv run pytest -m "not integration"   # fast unit suite, no Docker
uv run pytest -m integration         # Postgres 16 (testcontainers) and MLflow on SQLite
uv run ruff check . && uv run mypy src
```

### Run the stack

The compose file starts Postgres, the feature-store Postgres, MLflow, the migrations, the API, an experiment worker, an inference worker and the console:

```bash
docker compose up --build
```

See [docs/deploy.md](docs/deploy.md) for migrations, the DSN each service uses and production notes.

### Watch it work: the web console

A small read-only console shows the system live. Pages:
- **Queue:** depth by queue and state, runnable versus blocked work, live leases with heartbeat ages.
- **Chains** and their steps.
- **Run attempts.**
- **Publishing ledger**, with a forecast preview.
- **Models:** champions and promotion history.
- **Time playground:** try any grid and see the origin, targets and run times.

```bash
uv sync --extra console
uv run peyto-console --dsn postgresql://console_role@localhost:5432/forecast_app   # http://127.0.0.1:8002
```

The time playground works without a database. See [docs/console.md](docs/console.md).

### Write a model plugin

```python
from peyto.contracts import Capabilities, ForecastInputs, ForecastOutput


class MyModel:
    name = "my_model"  # must match the entry-point name
    version = "0.1.0"
    capabilities = Capabilities(
        requires_fit=True,
        global_model=True,
        past_covariates=False,
        future_covariates=False,
        static_covariates=False,
        output="quantile",
    )
    params_schema = MyParams  # a pydantic model

    def fit(self, inputs: ForecastInputs, *, seed=None): ...
    def predict(self, inputs: ForecastInputs, *, quantiles=(0.5,)) -> ForecastOutput: ...
    def save(self, directory): ...
    @classmethod
    def load(cls, directory, manifest): ...
```

Register it under the `peyto.models` entry point. `run_conformance(MyModel)` then tells you whether it is ready.

## Project layout

```
src/peyto/timegrid/     periods, grids, origin, run and lag rules
src/peyto/contracts.py  the Forecaster protocol and its data types
src/peyto/plugins/      seasonal_naive, ar_recursive, recursive base, discovery
src/peyto/conformance.py  the registration gate
src/peyto/jobqueue/     queue client, leases, chains
src/peyto/publish.py    exactly-once publishing
src/peyto/registry/     model registry port and adapters
src/peyto/promotion/    promotion gate and promote/rollback service
db/migrations/          Postgres schema, roles and fenced functions
docs/                   design document, decisions log, architecture diagram
```

## Documentation

- [Design document](docs/forecast_platform_v0.html): the full v0 design, requirements and rationale.
- [Decisions log](docs/decisions.md): choices made on top of the design, with reasons.

## License

[Apache License 2.0](LICENSE)
