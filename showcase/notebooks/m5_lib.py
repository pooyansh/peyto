"""Helpers shared by the M5 notebooks (marimo ``m5.py`` and Jupyter ``m5.ipynb``).

The notebooks stay thin: loading, the EDA aggregates, the local backtests and the read of the
official forecasts from the API live here, free of any plotting or notebook framework.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

__all__ = [
    "API_KEY_ENV",
    "API_URL_ENV",
    "DEFAULT_API_URL",
    "LOAD_COMMAND",
    "STACK_HELP",
    "ApiUnavailable",
    "SpecTrial",
    "available_plugins",
    "backfill_origins",
    "daily_totals",
    "day_of_week",
    "events_vs_sales",
    "fetch_forecasts",
    "gbm_missing_help",
    "load_events",
    "load_observations",
    "local_spec",
    "make_source",
    "missing_data_message",
    "repo_root",
    "run_backtest",
    "run_backtests",
    "series_summary",
    "top_series",
    "zero_share",
]

TZ = "America/Los_Angeles"
DATASET = "target_values"
LOAD_COMMAND = "uv run python -m showcase.data.m5 --out showcase/out/m5.parquet"
DEFAULT_API_URL = "http://localhost:8000"
API_URL_ENV = "PEYTO_API_URL"
API_KEY_ENV = "PEYTO_API_KEY"
GBM_PLUGIN = "mlf_gbm"
GBM_PARAMS: dict[str, Any] = {"engine": "lightgbm", "clip_min": 0.0}
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
REQUEST_TIMEOUT_SECONDS = 10.0
STACK_HELP = (
    "The peyto API is not reachable or no key is set. Bring the stack up with\n"
    "  uv run peyto-deploy -c showcase/deploy.showcase.yaml compose -- "
    "--profile registry --profile serve up -d --build\n"
    "then run the driver, which backfills the official forecasts:\n"
    "  uv run python -m showcase.run m5 --engines lightgbm,catboost\n"
    "and create a viewer key (printed once) with\n"
    "  docker compose -p peyto exec -T api peyto-api create-key --principal notebook "
    "--roles viewer\n"
    f"then export it as {API_KEY_ENV} (and {API_URL_ENV} if the API is not at "
    f"{DEFAULT_API_URL})."
)


class ApiUnavailable(RuntimeError):
    """The API could not be read (unreachable, unauthorised or nothing published)."""


def repo_root(start: Path | None = None) -> Path:
    """The repository root: the nearest parent of ``start`` (default: here) with a pyproject."""
    here = (start or Path(__file__)).resolve()
    for parent in (here, *here.parents):
        if (parent / "pyproject.toml").is_file() and (parent / "showcase").is_dir():
            return parent
    raise FileNotFoundError(f"no repository root above {here}")


def missing_data_message(path: Path) -> str:
    """The text shown when the observations file does not exist."""
    return (
        f"`{path}` does not exist. Load the M5 data first (about 130 MB download):\n\n"
        f"    {LOAD_COMMAND}"
    )


def load_observations(path: Path) -> pd.DataFrame:
    """Read the observations file: ``series_id``, ``ds`` (UTC), ``y`` and a local ``day`` date."""
    frame = pq.read_table(path, columns=["series_id", "ds", "y"]).to_pandas()
    frame["day"] = frame["ds"].dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    return frame


def load_events(path: Path) -> pd.DataFrame | None:
    """Read ``m5_events.parquet`` with a local ``day`` date, or ``None`` when it is missing."""
    if not path.is_file():
        return None
    frame = pq.read_table(path).to_pandas()
    frame["day"] = pd.to_datetime(frame["date"])
    return frame


def series_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Series count, row count and the first and last day."""
    return {
        "series": int(frame["series_id"].nunique()),
        "rows": len(frame),
        "first_day": frame["day"].min().date(),
        "last_day": frame["day"].max().date(),
        "days": int(frame["day"].nunique()),
    }


def daily_totals(frame: pd.DataFrame) -> pd.Series:
    """Total units per day over all series."""
    return frame.groupby("day")["y"].sum()


def day_of_week(frame: pd.DataFrame) -> pd.Series:
    """Mean daily total by weekday (Monday first)."""
    totals = daily_totals(frame)
    by_name = totals.groupby(totals.index.dayofweek).mean()
    by_name.index = pd.Index([WEEKDAYS[i] for i in by_name.index], name="weekday")
    return by_name


def zero_share(frame: pd.DataFrame) -> pd.Series:
    """Share of days with zero sales, per series (intermittency), highest first."""
    return (frame["y"] == 0).groupby(frame["series_id"]).mean().sort_values(ascending=False)


def top_series(frame: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """The ``n`` series with the most units: total, mean per day and zero share."""
    grouped = frame.groupby("series_id")["y"]
    table = pd.DataFrame({"total": grouped.sum(), "mean_per_day": grouped.mean()})
    table["zero_share"] = zero_share(frame)
    return table.sort_values("total", ascending=False).head(n)


def events_vs_sales(frame: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Mean daily total on event and SNAP days against the other days.

    Returns:
        One row per group (``event day``, ``no event``, ``SNAP day``, ``no SNAP``) with the
        number of days and the mean total units.
    """
    joined = daily_totals(frame).rename("units").reset_index().merge(events, on="day", how="left")
    has_event = joined["event_name_1"].notna() | joined["event_name_2"].notna()
    snap = joined["snap_CA"].fillna(0).astype(int) == 1
    groups = {"event day": has_event, "no event": ~has_event, "SNAP day": snap, "no SNAP": ~snap}
    rows = [
        {
            "group": name,
            "days": int(mask.sum()),
            "mean_units": float(joined.loc[mask, "units"].mean()),
        }
        for name, mask in groups.items()
    ]
    return pd.DataFrame(rows)


def local_spec(spec_file: Path, n_origins: int, step: int | None = None) -> dict[str, Any]:
    """The showcase spec as a dict that reads both feature views from one in-memory dataset."""
    doc: dict[str, Any] = yaml.safe_load(spec_file.read_text(encoding="utf-8"))
    doc["data"]["target"] = {"feature_view": DATASET, "column": "y"}
    doc["data"]["features"]["history"] = {"feature_view": DATASET, "column": "y"}
    doc["backtest"]["n_origins"] = n_origins
    if step is not None:
        doc["backtest"]["step"] = step
    return doc


def make_source(frame: pd.DataFrame, series: Sequence[str]) -> Any:
    """An in-memory feature source holding ``series``; everything is known at the last day's end.

    Each row's availability is its ``event_timestamp``-like next local midnight, so the loaded
    time is set past the last period: the backtest's own ``as_of`` decides what it may see.
    """
    from peyto.features import InMemoryFeatureSource

    subset = frame[frame["series_id"].isin(list(series))]
    table = pa.Table.from_pandas(subset[["series_id", "ds", "y"]], preserve_index=False)
    source = InMemoryFeatureSource()
    source.add(DATASET, table, datetime(2000, 1, 1, tzinfo=UTC))
    return source


def backfill_origins() -> list[datetime]:
    """The origins the showcase driver backfills (``showcase.run`` defaults)."""
    from showcase.run import backfill_origins as driver_origins

    return driver_origins()


def available_plugins() -> set[str]:
    """Names of the installed forecaster plugins."""
    from peyto.plugins.discovery import discover_plugins

    return set(discover_plugins())


def gbm_missing_help() -> str:
    """How to run the notebook with the LightGBM plugin."""
    return (
        f"The `{GBM_PLUGIN}` plugin is not installed, so only seasonal_naive is compared. "
        "Start the notebook with the plugin and LightGBM:\n"
        "  uv run --with matplotlib --with marimo --with lightgbm --with-editable . "
        "--with-editable showcase/plugins/peyto-mlforecast marimo edit showcase/notebooks/m5.py\n"
        "(Jupyter: the same --with options before `jupyter lab`.)"
    )


@dataclass(frozen=True)
class SpecTrial:
    """One model tried in the local backtest."""

    label: str
    plugin: str
    params: dict[str, Any]


def run_backtests(
    frame: pd.DataFrame,
    spec_file: Path,
    *,
    n_series: int,
    n_origins: int,
    with_gbm: bool,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Backtest seasonal_naive (and ``mlf_gbm`` when asked) on the busiest ``n_series`` series.

    Args:
        frame: Observations from :func:`load_observations`.
        spec_file: The showcase spec.
        n_series: Number of series, taken by total units.
        n_origins: Number of walk-forward origins (weekly steps, newest last).
        with_gbm: Also run the ``mlf_gbm`` plugin (it must be installed).

    Returns:
        The per-``h`` table (``model``, ``h``, ``n_cells``, ``wape``, ``mae``,
        ``skill_vs_snaive``) and the overall WAPE per model.
    """
    from peyto.specs.model import ForecastSpec

    series = list(top_series(frame, n_series).index)
    source = make_source(frame, series)
    doc = local_spec(spec_file, n_origins)
    as_of = frame["ds"].max().to_pydatetime() + pd.Timedelta(days=2)
    trials = [SpecTrial("seasonal_naive", "seasonal_naive", {})]
    if with_gbm:
        trials.append(SpecTrial("mlf_gbm/lightgbm", GBM_PLUGIN, dict(GBM_PARAMS)))
    tables: list[pd.DataFrame] = []
    overall: dict[str, float] = {}
    for trial in trials:
        trial_doc = json.loads(json.dumps(doc, default=str))
        if trial.plugin != trial_doc["model"]["plugin"]:
            trial_doc["model"] = {**trial_doc["model"], "plugin": trial.plugin}
            trial_doc["model"]["params"] = trial.params
            trial_doc["model"].pop("compute", None)
        spec = ForecastSpec.model_validate(trial_doc)
        result = run_backtest(spec, source, as_of)
        tables.append(result.by_h.assign(model=trial.label))
        overall[trial.label] = float(result.result.metrics["wape"])
    combined = pd.concat(tables, ignore_index=True)
    return combined[["model", "h", "n_cells", "wape", "mae", "skill_vs_snaive"]], overall


def run_backtest(spec: Any, source: Any, as_of: datetime) -> Any:
    """``peyto.experiment.backtest_local`` for ``spec`` on ``source`` as known at ``as_of``."""
    from peyto.experiment import backtest_local

    return backtest_local(spec, source=source, as_of=as_of)


def fetch_forecasts(
    spec: str,
    origins: Sequence[datetime],
    series_ids: Sequence[str],
    *,
    base_url: str | None = None,
    key: str | None = None,
) -> pd.DataFrame:
    """Read the published forecasts of ``series_ids`` at each origin from ``GET /v1/forecasts``.

    Args:
        spec: Spec name.
        origins: Origins (period starts) that were backfilled.
        series_ids: Series to read.
        base_url: API base URL; defaults to ``$PEYTO_API_URL`` or ``http://localhost:8000``.
        key: A viewer key; defaults to ``$PEYTO_API_KEY``.

    Raises:
        ApiUnavailable: No key, the API is unreachable, or a request is refused.
    """
    base = (base_url or os.environ.get(API_URL_ENV) or DEFAULT_API_URL).rstrip("/")
    token = key or os.environ.get(API_KEY_ENV)
    if not token:
        raise ApiUnavailable(f"{API_KEY_ENV} is not set")
    rows: list[dict[str, Any]] = []
    for origin in origins:
        for sid in series_ids:
            query = urllib.parse.urlencode(
                {"spec": spec, "origin": origin.isoformat(), "series_id": sid, "limit": 1000}
            )
            page = _get_json(f"{base}/v1/forecasts?{query}", token)
            rows.extend({**item, "origin": origin} for item in page["items"])
    if not rows:
        raise ApiUnavailable("the API returned no forecast rows")
    frame = pd.DataFrame(rows)
    frame["ds"] = pd.to_datetime(frame["ds"], utc=True)
    return frame


def _get_json(url: str, key: str) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"X-API-Key": key})
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            body: dict[str, Any] = json.load(response)
            return body
    except urllib.error.HTTPError as exc:
        raise ApiUnavailable(f"{url.split('?')[0]} answered {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ApiUnavailable(f"cannot reach {url.split('?')[0]}: {exc}") from exc
