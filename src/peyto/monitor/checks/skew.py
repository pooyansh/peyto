"""Online/offline skew: does the online window equal the offline history it was built from."""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import psycopg

from peyto.features.online import OnlineFeatureSource, OnlineWindow, history_from_windows
from peyto.features.port import FeatureSource
from peyto.monitor.checks.base import LoadedSpec, Observation
from peyto.monitor.checks.materialized import last_materialize
from peyto.specs.model import ForecastSpec
from peyto.timegrid import TimeGrid, previous_periods

__all__ = ["DEFAULT_SAMPLE", "MAX_DETAIL_CELLS", "RTOL", "OnlineSkewCheck", "online_skew"]

log = logging.getLogger(__name__)

CHECK_NAME = "online_skew"
RTOL = 1e-9
MAX_DETAIL_CELLS = 20
DEFAULT_SAMPLE = 20

Cell = tuple[str, datetime]
_MISSING = object()


def _window_starts(grid: TimeGrid, origin: datetime, n: int) -> list[datetime]:
    earlier = previous_periods(grid, origin, n - 1) if n > 1 else ()
    if earlier is None:
        raise ValueError(f"grid has fewer than {n} periods up to {origin.isoformat()}")
    return [*(p.start for p in earlier), origin]


def _agree(online: float, offline: float | object) -> bool:
    if offline is _MISSING:
        # The offline Feast read drops NaN (I-21): a NaN online cell has no offline twin.
        return math.isnan(online)
    assert isinstance(offline, float)
    return math.isclose(online, offline, rel_tol=RTOL, abs_tol=0.0)


def _by_series(table: Any) -> dict[str, dict[datetime, float]]:
    cols = table.to_pydict()
    out: dict[str, dict[datetime, float]] = {}
    for sid, ds, y in zip(cols["series_id"], cols["ds"], cols["y"], strict=True):
        out.setdefault(sid, {})[ds] = y
    return out


def _mismatches(
    sid: str, online: dict[datetime, float], offline: dict[datetime, float]
) -> list[Cell]:
    bad = [(sid, d) for d, y in online.items() if not _agree(y, offline.get(d, _MISSING))]
    bad += [(sid, d) for d in offline if d not in online]
    return sorted(bad, key=lambda c: c[1])


def _offline_cells(
    offline: FeatureSource,
    spec: ForecastSpec,
    grid: TimeGrid,
    as_of: datetime,
    windows: dict[str, OnlineWindow],
) -> dict[str, dict[datetime, float]]:
    """The offline cells of every sampled window, read with ONE ``history`` call.

    Each window is compared at its own newest period; the read spans all of them and each
    series keeps only its own window's periods.
    """
    starts = {
        sid: _window_starts(grid, w.window_end, spec.data.features.history_window)
        for sid, w in windows.items()
    }
    every = sorted({d for periods in starts.values() for d in periods})
    table = offline.history(
        spec.data.target.feature_view,
        start=every[0],
        end=max(w.window_end for w in windows.values()),
        as_of=as_of,
        series=sorted(windows),
        periods=every,
    )
    read = _by_series(table)
    return {
        sid: {d: y for d, y in read.get(sid, {}).items() if d in set(periods)}
        for sid, periods in starts.items()
    }


def online_skew(
    online: OnlineFeatureSource,
    offline: FeatureSource,
    spec: ForecastSpec,
    grid: TimeGrid,
    as_of: datetime,
    k: int,
    rng: random.Random,
) -> Observation:
    """Compare up to ``k`` sampled online windows with the offline history read at ``as_of``.

    Series known offline at ``as_of`` that also have an online window are sampled with ``rng``
    (seed it for a repeatable sample). Each window is compared, at its own newest period, with
    ``offline.history`` for the same periods: values must agree within rtol 1e-9; an online NaN
    equals a cell missing offline (I-21). ``value`` is the number of mismatching cells; breached
    when any. ``details`` holds the sample size and up to ``MAX_DETAIL_CELLS`` mismatches.

    Args:
        online: Source of ``target_recent`` windows (needs ``raw_windows``).
        offline: Point-in-time source of the same data.
        spec: The spec whose target dataset and ``history_window`` define the window.
        grid: The spec's grid.
        as_of: Knowledge time of the offline read (the materialize as_of).
        k: Maximum number of series to compare.
        rng: Random generator for the sample.
    """
    dataset = spec.data.target.feature_view
    known = offline.series(dataset, as_of=as_of)
    windows = online.raw_windows(known)
    have = [sid for sid in sorted(known) if windows.get(sid) is not None]
    sampled = sorted(rng.sample(have, min(k, len(have))))
    bad: list[Cell] = []
    chosen = {sid: w for sid in sampled if (w := windows[sid]) is not None}
    if chosen:
        theirs = _offline_cells(offline, spec, grid, as_of, chosen)
        for sid, window in chosen.items():
            mine = history_from_windows({sid: window}, spec, grid, window.window_end)
            bad += _mismatches(sid, _by_series(mine).get(sid, {}), theirs[sid])
    shown = [{"series": s, "ds": d.isoformat()} for s, d in bad[:MAX_DETAIL_CELLS]]
    details = {"sampled": len(sampled), "mismatches": shown, "truncated": len(bad) > len(shown)}
    return Observation(
        CHECK_NAME, spec.metadata.name, float(len(bad)), bool(bad), details, spec=spec.metadata.name
    )


class OnlineSkewCheck:
    """:func:`online_skew` for every stored spec, as a :class:`Check`.

    The offline read happens at the ``as_of`` of the newest successful materialize, the state
    the online store was built from; before the first materialize there is nothing to compare.

    Args:
        online: Source of ``target_recent`` windows.
        offline: Point-in-time source of the same data.
        k: Maximum number of series compared per spec.
        seed: Seed of the series sample (None: not repeatable).
    """

    names: tuple[str, ...] = (CHECK_NAME,)

    def __init__(
        self,
        online: OnlineFeatureSource,
        offline: FeatureSource,
        *,
        k: int = DEFAULT_SAMPLE,
        seed: int | None = None,
    ) -> None:
        self._online = online
        self._offline = offline
        self._k = k
        self._rng = random.Random(seed)

    def run(
        self, conn: psycopg.Connection[Any], now: datetime, specs: Sequence[LoadedSpec]
    ) -> list[Observation]:
        materialized = last_materialize(conn)
        if materialized is None:
            return []
        out: list[Observation] = []
        for loaded in specs:
            try:
                out.append(
                    online_skew(
                        self._online,
                        self._offline,
                        loaded.spec,
                        loaded.grid,
                        materialized.as_of,
                        self._k,
                        self._rng,
                    )
                )
            except Exception:  # one spec (a missing view) must not hide the others
                log.exception("online skew check failed for spec %s", loaded.name)
        return out
