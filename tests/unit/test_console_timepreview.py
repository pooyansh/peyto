"""Time-grid preview: origin, targets and run times for a form-supplied grid."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from peyto.console.timepreview import preview
from peyto.timegrid import GridError

AT = datetime(2026, 12, 1, 10, 23, tzinfo=UTC)


def _utc(h: int, m: int, day: int = 1) -> datetime:
    return datetime(2026, 12, day, h, m, tzinfo=UTC)


def test_fixed_grid_origin_targets_and_run_times() -> None:
    p = preview({"kind": "fixed", "every": "10m"}, "UTC", "2m", AT, 3, 0, timedelta(minutes=30))
    assert p.origin.start == _utc(10, 10)
    assert [t.start for t in p.targets] == [_utc(10, 20), _utc(10, 30), _utc(10, 40)]
    assert list(p.run_times) == [_utc(10, 32), _utc(10, 42), _utc(10, 52)]


def test_gap_shifts_targets() -> None:
    p = preview({"kind": "fixed", "every": "10m"}, "UTC", "2m", AT, 2, 2, timedelta(minutes=10))
    assert [t.start for t in p.targets] == [_utc(10, 40), _utc(10, 50)]
    assert p.origin.start == _utc(10, 10)


def test_calendar_grid_skips_holidays_and_weekends() -> None:
    cfg = {
        "kind": "calendar",
        "first": date(2026, 12, 21),
        "last": date(2026, 12, 31),
        "holidays": ["2026-12-25", date(2026, 12, 28)],
    }
    at = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
    p = preview(cfg, "America/Toronto", "1h", at, 2, 0, timedelta(days=7))
    assert p.origin.start == datetime(2026, 12, 23, 5, 0, tzinfo=UTC)  # local midnight, EST
    assert [t.start.astimezone(ZoneInfo("America/Toronto")).date() for t in p.targets] == [
        date(2026, 12, 24),
        date(2026, 12, 29),
    ]
    # Period end + 1h for trading days whose end falls in the window: Dec 24, 29, 30.
    assert [t.day for t in p.run_times] == [25, 30, 31]
    assert all(t.hour == 6 for t in p.run_times)


@pytest.mark.parametrize(
    ("cfg", "tz", "lag"),
    [
        ({"kind": "nope"}, "UTC", "1m"),
        ({"kind": "fixed", "every": "10m"}, "Not/AZone", "1m"),
        ({"kind": "fixed", "every": "10m"}, "UTC", "bogus"),
    ],
)
def test_invalid_input_raises_value_error(cfg: dict[str, str], tz: str, lag: str) -> None:
    with pytest.raises((ValueError, GridError)):
        preview(cfg, tz, lag, AT, 1, 0, timedelta(hours=1))


def test_window_with_too_many_periods_is_rejected() -> None:
    with pytest.raises(ValueError, match="too many|more than"):
        preview({"kind": "fixed", "every": "1s"}, "UTC", "1s", AT, 1, 0, timedelta(days=1))
