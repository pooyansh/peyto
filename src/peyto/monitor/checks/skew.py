"""Online/offline skew: does the online window equal the offline history it was built from."""

from __future__ import annotations

import logging
import math
import random
from datetime import datetime
from typing import Any

import psycopg

from peyto.features.online import OnlineFeatureSource, OnlineWindow, history_from_windows
from peyto.features.port import FeatureSource
from peyto.monitor.checks.base import Observation, stored_specs
from peyto.specs.loading import spec_grid
from peyto.specs.model import ForecastSpec
from peyto.timegrid import TimeGrid, previous_periods

__all__ = ["DEFAULT_SAMPLE", "MAX_DETAIL_CELLS", "RTOL", "OnlineSkewCheck", "online_skew"]

log = logging.getLogger(__name__)

CHECK_NAME = "online_skew"
RTOL = 1e-9
MAX_DETAIL_CELLS = 20
DEFAULT_SAMPLE = 20
_LAST_MATERIALIZE_AS_OF = (
    "SELECT r.as_of FROM core.runs r JOIN core.jobs j ON j.id = r.job_id"
    " WHERE j.kind = 'materialize' AND j.state = 'SUCCEEDED' AND r.outcome = 'SUCCEEDED'"
    " AND r.manifest ? 'materialized_to' ORDER BY r.finished_at DESC LIMIT 1"
)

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


def _cells(table: Any) -> dict[Cell, float]:
    cols = table.to_pydict()
    return {(s, d): y for s, d, y in zip(cols["series_id"], cols["ds"], cols["y"], strict=True)}


def _mismatches(
    offline: FeatureSource,
    spec: ForecastSpec,
    grid: TimeGrid,
    as_of: datetime,
    sid: str,
    window: OnlineWindow,
) -> list[Cell]:
    origin = window.window_end
    mine = history_from_windows({sid: window}, spec, grid, origin)
    starts = _window_starts(grid, origin, spec.data.features.history_window)
    theirs = offline.history(
        spec.data.target.feature_view,
        start=starts[0],
        end=origin,
        as_of=as_of,
        series=[sid],
        periods=starts,
    )
    on, off = _cells(mine), _cells(theirs)
    bad = [c for c, y in on.items() if not _agree(y, off.get(c, _MISSING))]
    bad += [c for c in off if c not in on]
    return sorted(bad, key=lambda c: c[1])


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
    for sid in sampled:
        window = windows[sid]
        assert window is not None  # `have` only holds series with a window
        bad += _mismatches(offline, spec, grid, as_of, sid, window)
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

    def run(self, conn: psycopg.Connection[Any], now: datetime) -> list[Observation]:
        row = conn.execute(_LAST_MATERIALIZE_AS_OF).fetchone()
        if row is None:
            return []
        out: list[Observation] = []
        for spec in stored_specs(conn):
            try:
                grid = spec_grid(conn, spec)
                out.append(
                    online_skew(self._online, self._offline, spec, grid, row[0], self._k, self._rng)
                )
            except Exception:  # one spec (a missing view, a bad grid) must not hide the others
                log.exception("online skew check failed for spec %s", spec.metadata.name)
        return out
