"""The online forecast: the batch predict path, fed from the online store.

Same origin rule, same horizon, same model call and the same sanity check as the batch
``predict`` handler, so the same origin and version give the same numbers (CMP-6).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

import pyarrow as pa

from peyto.contracts import ForecastInputs, value_columns
from peyto.features.errors import StaleHistory
from peyto.features.online import OnlineWindow
from peyto.serve.catalog import ServedSpec
from peyto.serve.models import LoadedModel
from peyto.specs.model import ForecastSpec
from peyto.timegrid import last_complete, target_periods, to_utc
from peyto.worker.output import sanity_check

__all__ = [
    "Clock",
    "ForecastRow",
    "InvalidOverrides",
    "OnlineBackend",
    "OnlineForecast",
    "OnlineStale",
    "SanityFailed",
    "TooManySeries",
    "online_forecast",
    "validate_overrides",
]

Clock = Callable[[], datetime]
Overrides = Mapping[str, Mapping[str, float]]


class OnlineBackend(Protocol):
    """What serve needs from the online store."""

    def latest_history(
        self, spec: ForecastSpec, grid: Any, series: Sequence[str], origin: datetime
    ) -> pa.Table:
        """History window of ``series`` ending at ``origin`` (raises ``StaleHistory``)."""
        ...

    def raw_windows(self, series: Sequence[str]) -> dict[str, OnlineWindow | None]:
        """The stored windows of ``series``."""
        ...

    def ping(self) -> None:
        """Raise if the store does not answer."""
        ...


class TooManySeries(ValueError):
    """More series than ``PEYTO_SERVE_MAX_SERIES`` (413)."""

    def __init__(self, n: int, limit: int) -> None:
        self.limit = limit
        super().__init__(f"{n} series requested; at most {limit} per request")


class InvalidOverrides(ValueError):
    """The overrides do not fit the spec (422)."""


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
        window_end: Newest period of the online history (equals ``origin`` unless stale).
        stale: True when the history ended before the clock's origin and was answered anyway.
        rows: Forecast rows ordered by series then ds.
        overrides: The accepted overrides (not applied to the model yet).
    """

    spec: str
    spec_version: int
    model_version: int
    origin: datetime
    as_of: datetime
    window_end: datetime
    stale: bool
    rows: tuple[ForecastRow, ...]
    overrides: Overrides


def validate_overrides(
    spec: ForecastSpec, targets: Sequence[datetime], raw: Overrides
) -> Overrides:
    """Check what-if overrides ``{covariate: {target ds ISO: value}}`` against the spec.

    Empty overrides are fine for any spec. A spec with no future covariates (no event
    calendar used as model input) accepts none.

    Raises:
        InvalidOverrides: If a value is set for a spec without future covariates, a ds is not
            an ISO-8601 target of this request, or a value is not a finite number.
    """
    given = {name: dict(values) for name, values in raw.items() if values}
    if not given:
        return {}
    events = spec.data.features.events
    if events is None or events.use != "model_input":
        raise InvalidOverrides(f"spec {spec.metadata.name!r} declares no future covariates")
    allowed = {to_utc(t) for t in targets}
    for name, values in given.items():
        for key, value in values.items():
            try:
                ds = to_utc(datetime.fromisoformat(key))
            except ValueError as exc:
                raise InvalidOverrides(f"{name}: {key!r} is not an ISO-8601 timestamp") from exc
            if ds not in allowed:
                raise InvalidOverrides(f"{name}: {key!r} is not a target period of this request")
            if not math.isfinite(value):
                raise InvalidOverrides(f"{name}[{key}]: value must be finite")
    return given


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


def _common_window_end(
    online: OnlineBackend, series: Sequence[str], origin: datetime, stale: StaleHistory
) -> datetime:
    """The one period every series' window ends at, for a stale answer.

    Raises:
        OnlineStale: If a series has no window, or the windows end at different periods.
    """
    windows = online.raw_windows(series)
    missing = sorted(s for s in series if windows.get(s) is None)
    if missing:
        raise OnlineStale(origin, missing, f"no online history for series: {missing}")
    ends = {w.window_end for w in windows.values() if w is not None}
    if len(ends) != 1:
        raise OnlineStale(origin, stale.stale, "series windows end at different periods")
    return ends.pop()


def _history(
    served: ServedSpec,
    online: OnlineBackend,
    series: Sequence[str],
    origin: datetime,
    allow_stale: bool,
) -> tuple[pa.Table, datetime]:
    """History at ``origin``, or (when allowed) at the windows' own origin."""
    try:
        return online.latest_history(served.spec, served.grid, series, origin), origin
    except StaleHistory as stale:
        if not allow_stale:
            raise OnlineStale(origin, stale.stale, str(stale)) from stale
        own = _common_window_end(online, series, origin, stale)
    try:
        return online.latest_history(served.spec, served.grid, series, own), own
    except StaleHistory as again:
        raise OnlineStale(own, again.stale, str(again)) from again


def online_forecast(
    served: ServedSpec,
    model: LoadedModel,
    online: OnlineBackend,
    *,
    series: Sequence[str],
    now: datetime,
    allow_stale: bool = False,
    overrides: Overrides | None = None,
) -> OnlineForecast:
    """Forecast ``series`` at the newest complete origin with one loaded model version.

    Args:
        served: The served spec and grid.
        model: The model version to use; every row comes from it.
        online: The online store.
        series: Distinct, non-empty series ids.
        now: The request time (the clock); the origin is the last complete period at ``now``.
        allow_stale: Answer from the window's own origin when history ends before the origin.
        overrides: What-if future-covariate values; validated, not applied yet.

    Raises:
        InvalidOverrides: See :func:`validate_overrides`.
        OnlineStale: If history is stale and ``allow_stale`` is off (or cannot be honoured).
        SanityFailed: If the model output fails the sanity check.
    """
    spec, grid = served.spec, served.grid
    origin = last_complete(grid, now, spec.time.data_lag).start
    history, used = _history(served, online, series, origin, allow_stale)
    targets = tuple(
        p.start for p in target_periods(grid, used, spec.horizon.steps, spec.horizon.gap)
    )
    accepted = validate_overrides(spec, targets, overrides or {})
    gap, steps = spec.horizon.gap, spec.horizon.steps
    inputs = ForecastInputs(
        history=history,
        origin=used,
        targets=targets,
        steps_ahead=tuple(range(gap + 1, gap + steps + 1)),
        tz=spec.time.timezone,
    )
    output = model.model.predict(inputs, quantiles=spec.model.quantiles)
    problems = sanity_check(output, n_series=len(set(series)), horizon=steps)
    if problems:
        raise SanityFailed(problems)
    return OnlineForecast(
        spec=spec.metadata.name,
        spec_version=served.version,
        model_version=model.version,
        origin=used,
        as_of=to_utc(now),
        window_end=used,
        stale=used < origin,
        rows=_rows(output.table, output.quantiles),
        overrides=accepted,
    )
