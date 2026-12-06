from datetime import UTC, datetime, timedelta

import pytest

from peyto.timegrid import FixedGrid, next_periods, target_periods

G = FixedGrid(every=timedelta(minutes=10), tz="UTC")
O = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)  # noqa: E741


def test_gap_skips_periods() -> None:
    assert target_periods(G, O, steps=3, gap=2) == next_periods(G, O, 5)[2:]


def test_gap_zero_equals_next_periods() -> None:
    assert target_periods(G, O, steps=3) == next_periods(G, O, 3)


def test_invalid_steps_or_gap_raise() -> None:
    with pytest.raises(ValueError):
        target_periods(G, O, steps=0)
    with pytest.raises(ValueError):
        target_periods(G, O, steps=1, gap=-1)
