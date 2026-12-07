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

## Highlights

- 🗄️ **Feature-store first.** Every model input comes from one feature store, read as of a point in time. *Why:* a backtest can't peek at the future, training and serving see the same features, and any past forecast can be rebuilt from exactly what was known then.
- 🕒 **Time you define.** Every 10 minutes, daily, market days, session bars or your own calendar; origins, targets and deadlines all follow from that one grid. *Why:* holidays, DST and late data are handled in one place instead of in every job.
- 🧩 **Any model.** A small `Forecaster` protocol plus an entry point; a conformance gate checks each plugin before it can be registered. *Why:* plugin bugs (leakage, wrong shape, crossed quantiles) are caught at registration, not in a production forecast.
- 🛡️ **Runs you can trust.** Fenced leases, retries that wait for late data, and exactly-once publishing through a (spec, origin) ledger. *Why:* a crashed or stalled worker can't publish a stale result, and no forecast is ever half-written or duplicated.
- 🚦 **Safe promotion.** A new model must beat a seasonal-naive benchmark and the current champion, then an approver signs off; rollback is one call. *Why:* production only changes on evidence, and every change can be undone and audited.
- 📈 **Scales out, not up.** Stateless API, add workers per queue, and every component has its own connection string, so databases split, replicate or shard by spec through configuration. *Why:* growth means adding processes and servers, not a redesign, and the feature store's heavy joins never slow the job queue.
- 🧱 **Few moving parts.** Postgres for state and queues, no message broker. *Why:* jobs and their results change in the same transaction, and there is one system to back up and monitor.

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="peyto v0 architecture" width="100%">
</p>

The platform Postgres holds specs, jobs, forecasts and the model registry's backend. The feature store runs on its own Postgres server, so heavy point-in-time joins never slow the job queue. Three queues (experiment, inference, monitoring) are served by separate workers that share one image. The full design is in [docs/forecast_platform_v0.html](docs/forecast_platform_v0.html).

## Feature-store first

No model, worker or notebook reads source tables directly. Every input goes through the feature store ([Feast](https://feast.dev)), and that single rule is what makes forecasts trustworthy:

| | |
|---|---|
| **Defined once** | A spec names a feature service, and the same definition feeds training, backtests, batch prediction and online serving, so nothing can drift. |
| **Point-in-time correct** | Every read is as of a moment. A backtest at an old origin sees only what was known then: no leakage from the future. |
| **Online = offline** | Batch reads the offline store, online serving reads the online store, both through the same feature service. A skew check compares the two after every refresh. |
| **Reproducible** | Values are stamped with when they became known, and corrections are new rows, so a rerun reads exactly the original inputs. |
| **Versioned** | Feature services in use are never edited. Changes ship as `_v2`, so old models keep running. |
| **Own storage, swappable** | The feature store runs on its own Postgres. Its offline store can move to Parquet or a warehouse, and its online store to Redis, by configuration. |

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
| 📋 | Workers and the first end-to-end run: backtest → train → promote → predict → publish | M6 |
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
