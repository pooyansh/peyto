# Model showcase

Real forecasting models on public datasets, taken through peyto's whole path (experiment, model
image, backtest, promotion gate, backfilled or scheduled forecasts). M5 comes first. Nothing under
`showcase/out/` is committed: downloads, caches, Parquet files and reports stay local and are
git-ignored.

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

1. Edit `storage.data_dir` in `showcase/deploy.showcase.yaml` to an absolute path of your own
   (for example `/Users/you/peyto-showcase-data`; no `$` or `..`; on Docker Desktop it must be a
   shared folder). Postgres, Feast, the registry and the model runs keep their data there, so it
   survives `down -v`.
2. Bring the stack up, with the registry that holds the model images:

   ```
   uv run peyto-deploy -c showcase/deploy.showcase.yaml compose -- \
     --profile registry --profile serve up -d --build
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

Two things come from the database rather than the API, through `docker compose exec postgres
psql`: the run id of a backtest job (the API has no job-to-run route, and `GET
/v1/runs/{id}/metrics` takes a run id) and the backtest accuracy by `h` (the metrics route returns
only the overall numbers, so the driver aggregates `forecast.backtest_cells`).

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
