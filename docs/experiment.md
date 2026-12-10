# Notebook experimentation (`peyto.experiment`)

`peyto.experiment` lets you develop a model in a notebook on the same code paths the worker
uses: the same feature reads, input building, backtest and conformance checks.

## Setup

Install the project with the Feast extra and set the environment of the feature store:

| Variable | Meaning |
| --- | --- |
| `PEYTO_FEATURE_SOURCE` | `postgres` (default) or `feast` |
| `PEYTO_FEATURES_DSN` | DSN of the features database (`postgres` source) |
| `FEAST_PG_HOST`, `FEAST_PG_PORT`, `FEAST_PG_DB`, `FEAST_PG_USER`, `FEAST_PG_PW`, `FEAST_PG_SSLMODE` | Feast offline/registry connection (`feast` source) |
| `PEYTO_REGISTRY`, `PEYTO_REGISTRY_ROOT` | Model registry for `register` (see the registry settings) |

Use a read-only database role for notebook reads. Every function also takes an explicit
`source=` (any `FeatureSource`) so you can pass an in-memory source in tests.

A spec is a `ForecastSpec`, a path to a YAML file, or YAML text. Grids over a named calendar
need the calendar days, so build the grid yourself (`peyto.timegrid.build_grid` with a
`CalendarSource`) and pass it as `grid=`; fixed grids need nothing.

## Functions

- `entity_frame(spec, origins, *, source=None, as_of=None, grid=None)` returns a pandas
  DataFrame, one row per series x origin x target step, with `entity_id`, `origin`, `step`,
  `target_ts` (the ISO UTC key in the feature view) and `event_timestamp` (the knowledge time).
- `build_inputs(spec, origin, *, as_of=None, source=None, grid=None)` returns `ForecastInputs`
  built by the worker's own builder. `as_of` defaults to the origin's natural run time, the
  period end plus `data_lag`, so you see what production would have seen.
- `backtest_local(spec, plugin_cls=None, *, params=None, source=None, as_of=None, grid=None)`
  runs the worker's walk-forward backtest in process and returns a `LocalBacktest` with
  `.result` (the worker's `BacktestResult`), `.by_h` (a DataFrame with one row per step ahead:
  `n_cells`, `wape`, `mae`, `skill_vs_snaive`) and `.spec`. `params` is merged over
  `spec.model.params` without changing the spec. `as_of` defaults to now.
- `register(spec, model, *, registry)` saves a fitted model, runs conformance, and registers
  it as a challenger tagged `source=notebook` and `conformance=passed|failed`.

## Example

```python
from datetime import datetime, timezone

from peyto.experiment import backtest_local, build_inputs, entity_frame, register
from peyto.plugins.seasonal_naive import SeasonalNaive, SeasonalNaiveParams
from peyto.registry import FilesystemRegistry

spec = "specs/demand.yaml"
origin = datetime(2026, 12, 4, 5, tzinfo=timezone.utc)

entity_frame(spec, [origin]).head()
inputs = build_inputs(spec, origin)

for season in (5, 10):
    run = backtest_local(spec, params={"season_length": season})
    print(season, run.result.metrics["wape"])
    print(run.by_h)

model = SeasonalNaive(SeasonalNaiveParams(season_length=5)).fit(inputs)
version = register(spec, model, registry=FilesystemRegistry("registry"))
```

## Guardrail

A notebook registration is a challenger with no backtest evidence: it has no
`backtest_run_id` and no `backtest_state`, and it is never made champion. The promotion gate
therefore fails `backtest_exists` until a worker backtest and train job for the spec produce
the evidence, and promotion still needs an approver. `backtest_local` results are for
iteration only and are not gate evidence.

A notebook registration records its environment, and workers compare the plugin's dependencies
against it when they load the model (`PEYTO_DEPS_CHECK`, see `docs/deploy.md`).

## Example notebook

`notebooks/experiment_example.py` is a [marimo](https://marimo.io) notebook that runs the whole loop on synthetic data with no database. It shows the entity rows, the inputs, a backtest by forecast step comparing two `season_length` values, and a notebook registration.

```bash
uv run --with marimo marimo edit notebooks/experiment_example.py   # interactive
uv run --with marimo python notebooks/experiment_example.py        # headless check
```
