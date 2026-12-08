"""history_from_windows: the history of an origin is capped at the origin."""

from __future__ import annotations

import pyarrow.compute as pc
import pytest
from serve_fakes import ORIGIN, STEP, WINDOW, FakeStore, make_grid, make_spec

from peyto.features.errors import StaleHistory
from peyto.features.online import FeastOnlineSource, history_from_windows, newest_at


def _windows(store: FakeStore, *series: str) -> dict:  # type: ignore[type-arg]
    return FeastOnlineSource(store).raw_windows(series)


def test_periods_after_the_origin_are_dropped_and_the_history_is_full() -> None:
    store = FakeStore()
    store.put("a", ORIGIN + 2 * STEP)

    table = history_from_windows(_windows(store, "a"), make_spec(), make_grid(), ORIGIN)

    assert table.num_rows == WINDOW
    assert pc.max(table["ds"]).as_py() == ORIGIN


def test_a_window_that_stops_before_the_origin_is_stale() -> None:
    store = FakeStore()
    store.put("a", ORIGIN - STEP)
    with pytest.raises(StaleHistory) as caught:
        history_from_windows(_windows(store, "a", "ghost"), make_spec(), make_grid(), ORIGIN)
    assert caught.value.stale == ("a", "ghost")


def test_newest_at_ignores_later_periods() -> None:
    store = FakeStore()
    store.put("a", ORIGIN + STEP)
    window = _windows(store, "a")["a"]
    assert window is not None
    assert newest_at(window, ORIGIN) == ORIGIN
    assert newest_at(window, ORIGIN - 100 * STEP) is None
