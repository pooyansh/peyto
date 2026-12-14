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

### Next (not built yet)

These steps arrive with `showcase/run.py` and `showcase/report.py`:

1. Bring up the compose stack and load `showcase/out/m5.parquet` with `peyto-load` inside the api
   container.
2. Build the model image of `peyto-mlforecast` (`peyto-model image build`).
3. Register the spec, run the backtest, train and promote the benchmark, then register each
   `mlf_gbm` version and let the gate decide against the champion.
4. Backfill forecasts at origins in 2016 with `POST /v1/runs`, and write the report by horizon.

## Plugin tests

`mlf_gbm` carries its own dependencies, so its tests run in a separate environment:

```
uv venv showcase/out/mlfvenv
uv pip install -p showcase/out/mlfvenv/bin/python -e . -e showcase/plugins/peyto-mlforecast pytest hypothesis
showcase/out/mlfvenv/bin/python -m pytest showcase/plugins/peyto-mlforecast/tests -q
```
