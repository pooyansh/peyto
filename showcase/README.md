# Model showcase

Real forecasting models on public datasets, taken through peyto's whole path (experiment, model
image, backtest, promotion gate, backfilled or scheduled forecasts). M5 comes first. Nothing under
`showcase/out/` is committed: downloads, caches, Parquet files and reports stay local and are
git-ignored.

## Launch the demo

Four steps, from the repository root with `uv sync` done and Docker running. Each is described in
detail below.

1. Load the data (about 130 MB download the first time, see [Load the data](#load-the-data)):

   ```
   uv run python -m showcase.data.m5 --out showcase/out/m5.parquet
   ```

2. Bring the stack up. Its data (Postgres, Feast, registry, MLflow, model runs) is kept in
   `showcase/out/data`; pass `--data-dir` for another folder and `--down` to stop it (see
   [Run it on the stack](#run-it-on-the-stack)):

   ```
   uv run python -m showcase.launch
   ```

3. Run the driver: it trains and gates the models and backfills the official forecasts (about
   16 minutes on a laptop):

   ```
   uv run python -m showcase.run m5 --engines lightgbm,catboost
   ```

4. Look at the results: the written report, and the [notebook](#the-notebook), which also reads the
   official forecasts from the API:

   ```
   uv run python -m showcase.report m5
   uv run --with marimo --with matplotlib marimo edit showcase/notebooks/m5.py
   ```

The notebook works after step 1 alone (data exploration and a local backtest); steps 2 and 3 are
only needed for its last section.

## M5 (Walmart unit sales), replicating it

### Prerequisites

* Repo checked out, `uv sync` done. The loader needs only peyto's own dependencies (pyarrow,
  numpy) and about 130 MB of disk for the download.
* Network access to `zenodo.org` for the first run only; later runs reuse the cache.

### Load the data

```
uv run python -m showcase.data.m5 --out showcase/out/m5.parquet
```

Options: `--store CA_1` and `--top 200` (the defaults), `--full` for all 30,490 series,
`--cache-dir`, `--events-out`.

Files land under `showcase/out/` (git-ignored):

| File | Content |
|---|---|
| `cache/m5/calendar.csv` | downloaded, 103,469 bytes |
| `cache/m5/sales_train_evaluation.csv` | downloaded, 121,736,518 bytes |
| `m5.parquet` | observations: `series_id`, `ds`, `y`, `event_timestamp` |
| `m5_events.parquet` | per-day event names and types, SNAP flags (a fixture for later steps) |

Expected output of the default subset (store CA_1, top 200 items by total units):

* 200 series, 1,941 days each, 388,200 rows
* `ds` from 2011-01-29 08:00 UTC to 2016-05-22 07:00 UTC (the period starts, local midnight in
  America/Los_Angeles, so the offset is 8 h in winter and 7 h in summer)
* `event_timestamp` is the next local midnight: the moment a day's total is known
* `m5_events.parquet`: 1,969 days (the calendar extends past the sales)
* series ids are `item_id + "_" + store_id`, for example `FOODS_1_004_CA_1`

### Checksums

Downloads are verified against the MD5 that the Zenodo record publishes
(`https://zenodo.org/api/records/10203108`) and pinned in `showcase/data/m5.py`:

```
3ffeab2991b0c8e861d008b39ea4c95c  calendar.csv
b806dfc9f30a745102b708c09951f6aa  sales_train_evaluation.csv
```

A cached file with the wrong checksum is downloaded again; a download that does not match is
discarded and the loader stops. Check by hand with `md5 showcase/out/cache/m5/*.csv`.

### Data source and licence

The data is the Zenodo copy (record 10.5281/zenodo.10203108) of the Kaggle "M5 Forecasting -
Accuracy" competition data, published for research and demonstration use. This repository does
not contain or redistribute it: each user downloads it from Zenodo. Do not commit it or publish
derived copies.

### The spec

`showcase/specs/m5_ca1_units.yaml`: daily grid in America/Los_Angeles, horizon 28, an expanding
backtest of 10 origins 7 days apart (the last origins fall in 2016),
metrics WAPE and MAE broken down by horizon, and a `skill_vs_snaive` gate that needs an approver.
The first version uses the built-in `seasonal_naive` (season 7) as the benchmark. Later versions
swap in `mlf_gbm` (`showcase/plugins/peyto-mlforecast`) with `engine: lightgbm` and then
`engine: catboost`. It is checked by `tests/unit/showcase/test_m5_spec.py`.

### Run it on the stack

The run needs Docker and uses the dev stack with model containers. The driver is unit-tested with
fakes (`tests/unit/showcase`) and was run end to end on a laptop (`--project` is the deployment
`name`, `peyto` unless you rename it).

1. Pick the data folder. `showcase.launch` uses `showcase/out/data` (git-ignored) unless you pass
   `--data-dir` with an absolute path (no `$`; on Docker Desktop it must be a shared folder).
   Postgres, Feast, the registry, MLflow and the model runs keep their data in `<folder>/peyto`, so
   it survives a restart and `down -v`.
2. Bring the stack up, with the registry that holds the model images:

   ```
   uv run python -m showcase.launch
   ```

   It writes `showcase/out/deploy.local.yaml` (the showcase deploy file with your folder as
   `storage.data_dir`), renders it and runs `docker compose up -d --build` through
   `peyto-deploy`. The equivalent by hand, after setting `storage.data_dir` in a copy of
   `showcase/deploy.showcase.yaml`:

   ```
   uv run peyto-deploy -c <your copy> render
   uv run peyto-deploy -c <your copy> compose -- --profile registry --profile serve up -d --build
   ```

3. Load the data (above), then run the showcase. The compose project is the deployment name
   (`peyto`); pass `--project` for another one:

   ```
   uv run python -m showcase.run m5 --engines lightgbm,catboost
   ```

   It creates admin, modeler, approver and viewer keys with `peyto-api create-key`, then:

   1. loads `showcase/out/m5.parquet` with `peyto-load --target feast` inside the api container
      (copied in with `docker compose cp`);
   2. registers `m5_ca1_units` with `seasonal_naive`, backtests it, trains it and promotes it as
      the first champion (the approver key signs);
   3. builds the base image and the `mlf_gbm` image into `localhost:5050` (a venv under
      `showcase/out/m5/imgvenv`; the commands are printed);
   4. for each engine, registers a new spec version (`mlf_gbm`, `engine`, `clip_min: 0`,
      `compute: big`), backtests, trains and asks for promotion. The gate's verdict and reasons are
      recorded, whether it promotes or refuses;
   5. backfills official forecasts at four weekly origins (2016-04-03 to 2016-04-24, so all 28
      days are known), one `POST /v1/runs` each, with the last promoted model.

   Progress is written to `showcase/out/m5/results.json` after every step. Run the same command
   again to resume: finished steps and recorded jobs are skipped (`--fresh` starts over).
4. Render the report:

   ```
   uv run python -m showcase.report m5
   ```

   It writes `showcase/out/m5/report.md`: overall metrics per model, WAPE and MAE by step ahead,
   the gate verdicts with reasons, the champion history, wall times, image size and the backfills.

The run id of a backtest job comes from the API (`run_id` in `GET /v1/jobs/{id}`, the newest
attempt's run, which `GET /v1/runs/{id}/metrics` takes). The backtest accuracy by `h` comes from the
database, through `docker compose exec postgres psql`: the metrics route returns only the overall
numbers, so the driver aggregates `forecast.backtest_cells` for the attempt of that run.

### The notebook

`showcase/notebooks/m5.py` (marimo) and `showcase/notebooks/m5.ipynb` (Jupyter, committed without
outputs) have the same four sections; the logic is in `showcase/notebooks/m5_lib.py` and the
figures in `m5_plots.py`.

* Data: reads `showcase/out/m5.parquet` (set `M5_PARQUET` for another path). If the file is
  missing it shows the loader command and stops.
* EDA: series count and date range, total daily units, the weekday pattern, the share of
  zero-sales days per series, the top items, and event and SNAP days against the others (from
  `m5_events.parquet`).
* Experiment: a local backtest with `peyto.experiment` on an in-memory feature source, using
  the showcase spec. It compares `seasonal_naive` with `mlf_gbm` (LightGBM) by step ahead, as WAPE
  and MAE. The default is the 20 busiest series and 3 origins (under a minute); the marimo
  dropdown, or `N_SERIES` and `N_ORIGINS` in the Jupyter notebook, raise it. `mlf_gbm` needs
  LightGBM and the plugin; without them the section runs `seasonal_naive` only and says how to add
  them.
* Official forecasts: reads the backfilled forecasts from `GET /v1/forecasts` (header `X-API-Key`)
  and plots mean and q10-q90 band against actuals for the three busiest series. It needs a viewer
  key in `PEYTO_API_KEY` and, if the API is not at `http://localhost:8000`, `PEYTO_API_URL`. The
  driver's keys are not kept, so create a viewer key (printed once):
  `docker compose -p peyto exec -T api peyto-api create-key --principal notebook --roles viewer`.
  If the API is unreachable or no key is set, the section prints how to bring the stack up and stops.

Marimo:

```
uv run --with marimo --with matplotlib marimo edit showcase/notebooks/m5.py
uv run --with marimo --with matplotlib python showcase/notebooks/m5.py   # headless, with asserts
```

Jupyter:

```
uv run --with jupyter --with matplotlib jupyter lab showcase/notebooks/m5.ipynb
```

To include LightGBM, add `--with lightgbm --with-editable . --with-editable
showcase/plugins/peyto-mlforecast` to either command (the plugin depends on peyto, so peyto is
added as editable too). Matplotlib, marimo and Jupyter are not dependencies of the project; `--with`
installs them for that run only. Before committing `m5.ipynb`, clear its outputs.

## Plugin tests

`mlf_gbm` carries its own dependencies, so its tests run in a separate environment:

```
uv venv showcase/out/mlfvenv
uv pip install -p showcase/out/mlfvenv/bin/python -e . -e showcase/plugins/peyto-mlforecast pytest hypothesis
showcase/out/mlfvenv/bin/python -m pytest showcase/plugins/peyto-mlforecast/tests -q
```

## Results of a live run (M5, store CA_1, top 200 items)

On a laptop (Docker Desktop, 4 CPU for the model container): about 16 minutes for the whole
driver after the stack was up. The `mlf_gbm` image is 378 MiB. LightGBM and CatBoost both beat
the seasonal naive benchmark by 12 to 13% in WAPE; LightGBM was promoted and CatBoost was refused
by the gate, because its WAPE is not within 1% of the champion's. `showcase/out/m5/report.md` has
the tables.
