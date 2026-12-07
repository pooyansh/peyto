"""Backoff for deferred predict jobs."""

from __future__ import annotations

from datetime import timedelta

import pytest

from peyto.worker.handlers.predict import defer_backoff


@pytest.mark.parametrize(
    ("period", "seconds"),
    [
        (timedelta(seconds=10), 5),  # tenth of a period is below the floor
        (timedelta(minutes=10), 60),
        (timedelta(hours=1), 300),  # capped
        (timedelta(days=1), 300),
    ],
)
def test_defer_backoff_is_a_tenth_of_the_period_within_bounds(
    period: timedelta, seconds: int
) -> None:
    assert defer_backoff(period) == seconds
