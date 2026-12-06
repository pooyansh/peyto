from collections.abc import Mapping
from datetime import timedelta
from typing import Any

import pytest

from peyto.timegrid import (
    CalendarGrid,
    CalendarSource,
    FixedGrid,
    GridError,
    InMemoryCalendarSource,
    build_grid,
    registry,
)


def test_build_fixed() -> None:
    g = build_grid({"kind": "fixed", "every": "10m"}, tz="UTC")
    assert isinstance(g, FixedGrid)
    assert g.every == timedelta(minutes=10)


def test_build_calendar(calendars: InMemoryCalendarSource) -> None:
    g = build_grid(
        {"kind": "calendar", "calendar": "tsx"}, tz="America/Toronto", calendars=calendars
    )
    assert isinstance(g, CalendarGrid)


def test_unknown_kind_lists_installed() -> None:
    with pytest.raises(GridError, match="fixed"):
        build_grid({"kind": "nope"}, tz="UTC")


def test_missing_kind() -> None:
    with pytest.raises(GridError):
        build_grid({}, tz="UTC")


def test_unhashable_kind_rejected() -> None:
    with pytest.raises(GridError):
        build_grid({"kind": ["fixed"]}, tz="UTC")


def test_plugin_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeEP:
        name = "fake"

        def load(self) -> Any:
            def from_config(
                cfg: Mapping[str, Any], tz: str, calendars: CalendarSource | None = None
            ) -> FixedGrid:
                return FixedGrid(every=timedelta(hours=1), tz=tz)

            return from_config

    monkeypatch.setattr(registry, "entry_points", lambda group: [FakeEP()])
    g = build_grid({"kind": "fake"}, tz="UTC")
    assert g.periods  # satisfies protocol
    assert isinstance(g, FixedGrid)
    assert g.every == timedelta(hours=1)


def test_plugin_returning_non_grid_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    class BadEP:
        name = "bad"

        def load(self) -> Any:
            return lambda cfg, tz, calendars=None: object()

    monkeypatch.setattr(registry, "entry_points", lambda group: [BadEP()])
    with pytest.raises(GridError):
        build_grid({"kind": "bad"}, tz="UTC")
