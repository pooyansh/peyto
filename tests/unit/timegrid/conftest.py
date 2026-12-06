"""Shared fixtures for timegrid tests."""

from __future__ import annotations

import pytest

from peyto.testing import daily_market_grid, market_days, session_market_grid
from peyto.timegrid import CalendarGrid, InMemoryCalendarSource


@pytest.fixture
def calendars() -> InMemoryCalendarSource:
    return InMemoryCalendarSource({"tsx": market_days()})


@pytest.fixture
def daily_grid() -> CalendarGrid:
    return daily_market_grid()


@pytest.fixture
def session_grid() -> CalendarGrid:
    return session_market_grid()
