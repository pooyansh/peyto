<p align="center">
  <img src="docs/Peyto%20Lake.webp" alt="Peyto Lake" width="100%">
</p>

<h1 align="center">peyto</h1>

<p align="center">
  <b>Model-agnostic forecasting service</b>
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB">
  <img alt="Typed: mypy strict" src="https://img.shields.io/badge/typed-mypy%20strict-2A6DB2">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue">
  <img alt="Status: v0" src="https://img.shields.io/badge/status-v0-yellowgreen">
</p>

---

Most forecasting code starts as a notebook and ends up as a tangle of cron jobs, ad-hoc tables and "which model is live?" questions. **peyto** is the layer underneath. You describe *what* to forecast and *when*, plug in *any* model, and peyto takes care of the time logic, runs, retries, publishing and safe promotion to production.

peyto is a typed Python 3.12 package. Its building blocks (time grids, the model contract, backtests, the conformance gate) are plain Python you can import in a notebook or a test. The same package also ships the services that run them around the clock. An HTTP API, queue workers, online serving, monitoring and a scheduler run from one image, deployed with Docker Compose today and on AWS through an OpenTofu module that is tested offline (see [docs/deploy-aws.md](docs/deploy-aws.md)).

## Highlights

- 🗄️ **Feature-store first.** Every model reads its inputs from one feature store, as of a point in time. A backtest therefore sees exactly what was known on that day and nothing later, so the accuracy you measure is the accuracy you get. Training and serving share the same feature definitions, and any past forecast can be rebuilt to explain what the model saw.
- 🕒 **Time you define.** Forecast every 10 minutes, every day, on market days or on your own calendar. You describe the grid once, and the origin, the target periods, run times and deadlines all follow from it. Holidays, daylight-saving changes and late data are handled in one place, so the same platform serves a high-frequency and a daily forecast without special cases.
- 🧩 **Any model.** Bring a model by implementing four methods and registering an entry point. Before it is accepted, a conformance gate checks that it doesn't look past the origin, returns the right shape and saves and loads without loss. Plugin bugs show up at registration rather than as a strange forecast in production, which keeps the door open to new libraries without lowering the bar.
- 🛡️ **Runs you can rely on.** Workers hold fenced leases, retry patiently when data arrives late, and publish through a ledger that allows exactly one forecast per spec and origin. A crashed or stalled worker can never overwrite a newer result, and consumers never read a half-written batch, so downstream systems can trust whatever they find.
- 🚦 **Safe promotion.** A new model version has to beat a seasonal-naive benchmark and the current champion on the same backtest origins, and then a person approves it. Rollback is a single call, and every change is audited. Production only moves on evidence, and a bad release costs minutes rather than a postmortem.
- 📈 **Scales out, not up.** The API keeps no state, workers are added per queue, and each component connects with its own connection string. When load grows you add processes, split databases onto their own servers or shard forecasts by spec, all through configuration. Because the feature store has its own server, its heavy point-in-time joins never slow down the job queue.
- 📦 **Models in their own image.** A model whose libraries clash with the platform's is built into its own image and trains, backtests and predicts in a container with no network, started by a small launcher (on Docker) or as an ECS task (on AWS). Workers never hold the Docker socket, and a worker restart doesn't kill a long training, because the next attempt picks up the running container.
- 🧱 **Few moving parts.** State and queues live in Postgres; there is no message broker. A job and its forecast are committed in the same transaction, so "done" always means the forecast exists, and there is one system to back up, monitor and reason about.

## Quick start

### Install

```bash
uv add "peyto @ git+https://github.com/pooyansh/peyto"
# with pip
pip install "peyto @ git+https://github.com/pooyansh/peyto"
```

The core install is the library (time grids, contracts, plugins, conformance). Services and integrations are optional extras.

| Extra | Adds |
|---|---|
| `api`, `worker`, `monitor`, `scheduler` | the control-plane API, queue workers, monitoring and the built-in scheduler |
| `console` | the read-only web console |
| `feast` | the Feast-backed feature store |
| `mlflow` | the MLflow model registry |
| `lineage`, `prefect` | OpenLineage events and the Prefect scheduler |
| `deploy` | live checks for `peyto-deploy` |
| `secrets-aws`, `secrets-azure`, `secrets-gcp` | cloud secret managers |

### Use it from Python

```python
from datetime import datetime, timedelta, timezone

from peyto.conformance import run_conformance
from peyto.plugins.seasonal_naive import SeasonalNaive, SeasonalNaiveParams
from peyto.testing.synthetic import make_inputs
from peyto.timegrid import FixedGrid, last_complete, target_periods

# A 10-minute grid whose data is complete 2 minutes after each period ends.
grid = FixedGrid(every=timedelta(minutes=10), tz="UTC")
now = datetime(2026, 12, 8, 10, 23, tzinfo=timezone.utc)
origin = last_complete(grid, at=now, data_lag=timedelta(minutes=2))
print(origin.start)  # 2026-12-08 10:10:00+00:00
print([p.start.strftime("%H:%M") for p in target_periods(grid, origin.start, steps=3)])
# ['10:20', '10:30', '10:40']

# Fit and forecast with the reference model on synthetic data.
inputs = make_inputs(grid=grid, n_series=2, n_periods=288, horizon=6)
model = SeasonalNaive(SeasonalNaiveParams(season_length=144)).fit(inputs)
forecast = model.predict(inputs, quantiles=(0.1, 0.5, 0.9))
print(forecast.table.select(["series_id", "ds", "h", "mean", "q10", "q90"]))

# The same gate a model must pass before the platform accepts it.
print(run_conformance(SeasonalNaive).passed)
```

To try a model on exactly the inputs production would see, against a real feature store, use the notebook SDK `peyto.experiment` ([docs/experiment.md](docs/experiment.md)).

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

## Model plugins

A model is a plain Python class that peyto finds through a package entry point. The platform gives it validated inputs and takes back a forecast table in a fixed shape. It never reaches into your training code, so a seasonal-naive baseline, a gradient-boosted model and a pretrained foundation model all run through the same queue, backtests and promotion gate.

```python
class MyModel:
    name = "my_model"  # what a spec names in model.plugin
    version = "1.0.0"
    capabilities = Capabilities(  # what the model needs and can do
        requires_fit=True,
        global_model=True,
        output="quantile",
        deterministic=True,
        past_covariates=False,
        future_covariates=False,
        static_covariates=False,
    )
    params_schema = MyParams  # a pydantic model; validates the spec's model.params

    def fit(self, inputs: ForecastInputs, *, seed=None) -> Self: ...
    def predict(self, inputs: ForecastInputs, *, quantiles=(0.5,)) -> ForecastOutput: ...
    def save(self, directory: str) -> ArtifactManifest: ...
    @classmethod
    def load(cls, directory: str, manifest: ArtifactManifest) -> Self: ...
```

```toml
# your package's pyproject.toml
[project.entry-points."peyto.models"]
my_model = "my_package.model:MyModel"
```

The model never works with calendars or dates. `ForecastInputs` carries the history up to the origin as an Arrow table (`series_id`, `ds`, `y`), plus the exact target periods and their step numbers. Those come from the spec's time grid, so the same model runs unchanged on 10-minute bars or on market days with holidays. Inputs are checked on the way in: a history row after the origin is rejected, so a model cannot leak the future even by accident.

`predict` returns one row per series and target: `series_id`, `origin`, `ds`, `h`, `mean` and one column per requested quantile (`q10`, `q50`, `q90`). Capabilities let the platform reject a spec the model can't serve when the spec is validated, rather than in a failed run. One example is a spec that asks for covariates the model doesn't read.

The path from a new class to production:

| Step | What happens |
|---|---|
| **Install** | The package goes into the worker image. Discovery refuses two packages that claim the same model name. |
| **Conformance gate** | The model runs on synthetic data on a daily market grid and a 10-minute grid, with and without a forecast gap. The gate checks output shape, monotone quantiles, a lossless save/load round trip, determinism, that undeclared covariates are ignored, and edge cases such as all-zero or one-row series. |
| **Backtest** | A worker runs a walk-forward backtest that scores the model against seasonal-naive and the current champion on the same origins. |
| **Promotion** | If it clears the spec's gate and is approved, it becomes champion, and inference workers load it from the registry. |

The reference implementation is [`seasonal_naive`](src/peyto/plugins/seasonal_naive.py).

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

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="peyto v0 architecture" width="100%">
</p>

The platform Postgres holds specs, jobs, forecasts and the model registry's backend. The feature store runs on its own Postgres server, so heavy point-in-time joins never slow the job queue. Three queues (experiment, inference, monitoring) are served by separate workers that share one image. The full design is in [docs/forecast_platform_v0.html](docs/forecast_platform_v0.html).

## Run the full stack

A plain `docker compose up --build` starts the platform Postgres, the feature-store Postgres, MLflow and Marquez with its own Postgres. The `migrate` and `feast-apply` jobs then set up the schemas and the feature definitions and exit. The long-running services are the `api`, the experiment and inference workers (`worker-exp`, `worker-inf`), the `monitor`, the built-in `scheduler` and the `console`.

```bash
docker compose up --build
```

The services a user usually opens are on these host ports.

| Service | Port |
|---|---|
| API | 8000 |
| Console | 8002 |
| MLflow UI | 5000 |
| Marquez API | 5002 |

Three groups sit behind compose profiles and are off by default. `--profile serve` adds the online `serve` service on port 8001, which needs `PEYTO_SERVE_SPECS` to name the specs to serve. `--profile lineage-ui` adds `marquez-web` on port 3000. `--profile prefect` adds `prefect-server` (port 4200) and `prefect-scheduler`, an alternative to the built-in `scheduler` that is selected with `PEYTO_SCHEDULER_MODE=prefect`.

The scheduler calls the API with its own key and stays idle until one exists, either in `PEYTO_SCHEDULER_KEY` or in the file `PEYTO_SCHEDULER_KEY_PATH` points at. See [docs/deploy.md](docs/deploy.md) for how to create that key.

To keep the data in a folder you choose, which also survives `docker compose down -v`, set `storage.data_dir` in a deployment file as described under "Where the data lives" in [docs/deploy.md](docs/deploy.md).

Every published port (api, serve, console, MLflow, Marquez, Prefect) is bound to `127.0.0.1` only, so the stack is not reachable from the network. [docs/deploy.md](docs/deploy.md) describes the cloud overlay, which puts Caddy and single sign-on in front of the console and MLflow, and covers migrations, the DSN each service uses and production notes.

To run the stack from a deployment file instead, see [Deployment file](docs/deploy.md#deployment-file).

### Web console

A small read-only console shows the system live. Pages:
- **Queue:** depth by queue and state, runnable versus blocked work, live leases with heartbeat ages.
- **Chains** and their steps.
- **Run attempts.**
- **Publishing ledger**, with a forecast preview.
- **Models:** champions and promotion history.
- **Accuracy:** scored forecasts by horizon and by origin.
- **Time playground:** try any grid and see the origin, targets and run times.

```bash
uv sync --extra console
PEYTO_CONSOLE_AUTH=none uv run peyto-console --dsn postgresql://console_role@localhost:5432/forecast_app   # http://127.0.0.1:8002
```

The time playground works without a database. The console has no login of its own; [docs/console.md](docs/console.md) explains how to run it and how the cloud overlay adds sign-in.

### Command-line tools

| Command | What it does |
|---|---|
| `peyto-api` | HTTP control-plane API for specs, runs, models and schedules |
| `peyto-worker` | queue worker for backtest, train, predict and materialize jobs |
| `peyto-serve` | low-latency online forecasts from the champion model |
| `peyto-monitor` | accuracy scoring, data and job checks, alerts and decay-triggered retrain |
| `peyto-scheduler` | creates runs from each spec's schedule |
| `peyto-console` | read-only web console |
| `peyto-migrate` | applies the Postgres schema and roles |
| `peyto-load` | loads observations into the feature store |
| `peyto-feast-apply` | registers the Feast feature definitions |
| `peyto-deploy` | renders and checks a deployment from one `peyto.deploy.yaml` |
| `peyto-launcher` | starts model containers for the workers, the only service that holds the Docker socket |
| `peyto-model` | builds and registers model images and the base image they start from |
| `peyto-model-runner` | runs a model inside its container (fit, predict, describe, conformance) |
| `peyto-secrets` | stores deployment secrets in the OS keychain or the cloud's secret manager |

## Roadmap

v0 is complete. The full pipeline runs on Docker Compose on a single machine, from backtest and training through promotion, batch and online prediction, publishing, monitoring and scheduled runs with lineage, and a smoke test drives one forecast through every service. Models with their own dependencies run in their own containers. The AWS deployment (ECS Fargate, RDS, S3 and Cognito) is built and tested offline. Next:

- **Model showcase.** A few real forecasting models on a public dataset, taken through the whole path from experiment to image, backtest, promotion and scheduled forecasts, with their accuracy reported. They show the deployment process end to end and become the test bed for v1.
- **Live cloud.** The AWS deployment goes live and is checked against a real account, then Kubernetes, Azure and GCP.
- **Known-future data.** Covariates and events known ahead of time (promotions, holidays, planned outages) as model inputs, with accuracy reported around those events.
- **MCP server.** Assistants and agents query forecasts and request runs through the API's own keys and roles.
- **Access and governance.** An SDK that reaches a running peyto with only its URL and a login, per-team ownership and per-dataset access checks.

The design document tags every part that is designed but not yet built as v1.

## Development

```bash
git clone git@github.com:pooyansh/peyto.git && cd peyto
uv sync

uv run pytest -m "not integration"   # fast unit suite, no Docker
uv run pytest -m integration         # Postgres 16 (testcontainers) and MLflow on SQLite
uv run ruff check . && uv run mypy src
```

<details>
<summary>Project layout</summary>

```
src/peyto/timegrid/     periods, grids, origin, run and lag rules
src/peyto/contracts.py  the Forecaster protocol and its data types
src/peyto/plugins/      seasonal_naive, ar_recursive, recursive base, discovery
src/peyto/conformance.py  the registration gate
src/peyto/specs/        ForecastSpec models, loading and layered validation
src/peyto/jobqueue/     queue client, leases, chains
src/peyto/publish.py    exactly-once publishing
src/peyto/partitions.py rolling forecast partitions by spec grid
src/peyto/registry/     model registry port and adapters
src/peyto/promotion/    promotion gate and promote/rollback service
src/peyto/features/     feature source port and adapters
src/peyto/feast_repo/   Feast entities, sources, views and services
src/peyto/worker/       queue workers for backtest, train, predict and materialize
src/peyto/executor/     where a model runs: in-process, subprocess, launcher, Docker or ECS
src/peyto/runner/       the model runner that runs inside a model container
src/peyto/images/       model image builds and the image catalog
src/peyto/placement.py  chooses in-process or a container for each model
src/peyto/experiment/   notebook SDK for inputs, local backtests and registration
src/peyto/metrics.py    forecast scoring metrics
src/peyto/monitor/      accuracy scoring, data checks, alerts and decay
src/peyto/retrain.py    incremental or full retrain selection
src/peyto/scheduler/    fires chains through the API, built-in loop or Prefect
src/peyto/schedules.py  wire format of the API's schedules endpoint
src/peyto/lineage/      run lineage events, file and OpenLineage emitters
src/peyto/api/          HTTP control-plane API
src/peyto/serve/        online forecast serving
src/peyto/console/      read-only web console
src/peyto/config/       secret resolution for environment variables
src/peyto/deploy/       peyto-deploy, renders compose and AWS from one deployment file
src/peyto/secrets_cli/  peyto-secrets, keychain and cloud secret stores
src/peyto/migrate.py    peyto-migrate, the SQL migration runner
src/peyto/testing/      synthetic data and calendars for tests
db/migrations/          Postgres schema, roles and fenced functions
db/features/            feature-store Postgres schema and roles
feature_repo/           Feast repository config for the feature store
deploy/                 MLflow and model base images, Caddy, monitoring config, AWS module
scripts/                compose smoke test and secrets generator
notebooks/              example experiment notebook
docs/                   design document, decisions log, architecture diagram
```

</details>

## Documentation

- [Design document](docs/forecast_platform_v0.html): the full v0 design, requirements and rationale.
- [Decisions log](docs/decisions.md): choices made on top of the design, with reasons.
- [Deployment](docs/deploy.md): the compose stack, migrations, database roles, the scheduler key and production notes.
- [Console](docs/console.md): the read-only web console, its pages and how to run it.
- [Experiment SDK](docs/experiment.md): trying a model on production inputs from a notebook.
- [Model runner](docs/model-runner.md): model images, the run directory and where each model runs.
- [AWS deployment](docs/deploy-aws.md): the OpenTofu module and how to deploy it.
- [Security limits](docs/security-limits.md): what the platform protects against and what it doesn't.

## License

[Apache License 2.0](LICENSE)
