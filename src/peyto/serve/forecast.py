"""The online forecast: the batch predict path, fed from the online store.

Same origin rule, same horizon, same model call and the same sanity check as the batch
``predict`` handler, so the same origin and version give the same numbers (CMP-6).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import pyarrow as pa

from peyto.contracts import value_columns
from peyto.features.errors import StaleHistory
from peyto.features.online import (
    OnlineFeatureSource,
    OnlineWindow,
    history_from_windows,
    newest_at,
)
from peyto.serve.models import LoadedModel, ServedSpec
from peyto.serve.target import resolve_target
from peyto.timegrid import Period, last_complete, target_periods, to_utc
from peyto.worker.inputs import forecast_inputs
from peyto.worker.output import sanity_check

__all__ = [
    "Clock",
    "ForecastRow",
    "OnlineForecast",
    "OnlineStale",
    "SanityFailed",
    "TooManySeries",
    "online_forecast",
]

Clock = Callable[[], datetime]


class TooManySeries(ValueError):
    """More series than ``PEYTO_SERVE_MAX_SERIES`` (413)."""

    def __init__(self, n: int, limit: int) -> None:
        self.limit = limit
        super().__init__(f"{n} series requested; at most {limit} per request")


class OnlineStale(Exception):
    """The online history does not end at the origin and the request cannot be answered."""

    def __init__(self, origin: datetime, stale: Sequence[str], reason: str) -> None:
        self.origin = origin
        self.stale = tuple(stale)
        super().__init__(reason)


class SanityFailed(Exception):
    """The model output failed the publish sanity check (500)."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("sanity check failed: " + "; ".join(problems))


@dataclass(frozen=True)
class ForecastRow:
    """One forecast value of one series at one target."""

    series_id: str
    ds: datetime
    h: int
    mean: float
    quantiles: Mapping[str, float]


@dataclass(frozen=True)
class OnlineForecast:
    """The answer to an online request.

    Attributes:
        spec: Spec name.
        spec_version: Stored spec version used.
        model_version: The one model version that produced every row.
        origin: Forecast origin (start of the newest complete period).
        as_of: The request's clock reading.
        stale: True when the answering origin is earlier than the clock's origin.
        rows: Forecast rows ordered by series then ds.
        target_period: The period that contains the requested target time, if one was asked for.
        h: The lag of ``target_period``; ``rows`` then hold only that lag.
    """

    spec: str
    spec_version: int
    model_version: int
    origin: datetime
    as_of: datetime
    stale: bool
    rows: tuple[ForecastRow, ...]
    target_period: Period | None = None
    h: int | None = None


def _rows(table: pa.Table, quantiles: Sequence[float]) -> tuple[ForecastRow, ...]:
    data = table.to_pydict()
    names = value_columns(quantiles)[1:]
    return tuple(
        ForecastRow(
            series_id=data["series_id"][i],
            ds=data["ds"][i],
            h=data["h"][i],
            mean=data["mean"][i],
            quantiles={n: data[n][i] for n in names},
        )
        for i in range(table.num_rows)
    )


def _target_rows(
    rows: tuple[ForecastRow, ...], series: Sequence[str], period: Period
) -> tuple[ForecastRow, ...]:
    """The rows at the period's start, chosen by time, not by the model's numbering of ``h``.

    Raises:
        SanityFailed: If the model gave anything but exactly one row per requested series there.
    """
    picked = tuple(r for r in rows if r.ds == period.start)
    got = sorted(r.series_id for r in picked)
    if got != sorted(set(series)):
        raise SanityFailed(
            [
                f"target period {period.start.isoformat()}: expected one row per requested "
                f"series ({len(set(series))}), the model gave {len(picked)}"
            ]
        )
    return picked


def _answer_origin(
    windows: Mapping[str, OnlineWindow | None],
    series: Sequence[str],
    origin: datetime,
    allow_stale: bool,
) -> datetime:
    """The origin to answer at: ``origin``, or with ``allow_stale`` the older one all share.

    A window past the origin is newer data, not stale: it counts as ending at the origin.
    The answer never moves forward.

    Raises:
        OnlineStale: If a series is not at the origin and the request cannot (or may not) be
            answered from an earlier one.
    """
    ends = {
        sid: None if (w := windows.get(sid)) is None else newest_at(w, origin) for sid in series
    }
    stale = sorted(sid for sid, end in ends.items() if end != origin)
    if not stale:
        return origin
    reason = f"history stale at origin {origin.isoformat()} for series: {stale}"
    if not allow_stale:
        raise OnlineStale(origin, stale, reason)
    missing = sorted(sid for sid, end in ends.items() if end is None)
    if missing:
        raise OnlineStale(origin, missing, f"no online history for series: {missing}")
    distinct = set(ends.values())
    if len(distinct) != 1:
        raise OnlineStale(origin, stale, "series windows end at different periods")
    (own,) = distinct
    assert own is not None
    return own


def online_forecast(
    served: ServedSpec,
    model: LoadedModel,
    online: OnlineFeatureSource,
    *,
    series: Sequence[str],
    now: datetime,
    allow_stale: bool = False,
    target: datetime | None = None,
) -> OnlineForecast:
    """Forecast ``series`` at the newest complete origin with one loaded model version.

    Args:
        served: The served spec and grid.
        model: The model version to use; every row comes from it.
        online: The online store.
        series: Distinct, non-empty series ids.
        now: The request time (the clock); the origin is the last complete period at ``now``.
        allow_stale: Answer from the window's own origin when history ends before the origin.
        target: Answer only the period that contains this aware time. It is resolved as soon as
            the answering origin is known (after the online window read, which ``allow_stale``
            needs to pick the origin) and before the history is built or the model runs.

    Raises:
        TargetError: If ``target`` is not in a forecastable period.
        OnlineStale: If history is stale and ``allow_stale`` is off (or cannot be honoured).
        SanityFailed: If the model output fails the sanity check.
    """
    spec, grid = served.spec, served.grid
    origin = last_complete(grid, now, spec.time.data_lag).start
    windows = online.raw_windows(series)
    used = _answer_origin(windows, series, origin, allow_stale)
    chosen: tuple[Period, int] | None = None
    if target is not None:
        targets = target_periods(grid, used, spec.horizon.steps, spec.horizon.gap)
        chosen = resolve_target(grid, used, targets, target, gap=spec.horizon.gap)
    try:
        history = history_from_windows(windows, spec, served.grid, used)
    except StaleHistory as exc:
        raise OnlineStale(used, exc.stale, str(exc)) from exc
    inputs = forecast_inputs(spec, grid, history, used)
    steps = spec.horizon.steps
    output = model.model.predict(inputs, quantiles=spec.model.quantiles)
    problems = sanity_check(output, n_series=len(set(series)), horizon=steps)
    if problems:
        raise SanityFailed(problems)
    rows = _rows(output.table, output.quantiles)
    if chosen is not None:
        rows = _target_rows(rows, series, chosen[0])
    return OnlineForecast(
        spec=spec.metadata.name,
        spec_version=served.version,
        model_version=model.version,
        origin=used,
        as_of=to_utc(now),
        stale=used < origin,
        rows=rows,
        target_period=None if chosen is None else chosen[0],
        h=None if chosen is None else chosen[1],
    )
