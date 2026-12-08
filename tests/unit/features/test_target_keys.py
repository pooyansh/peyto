"""The ``target_ts`` join key round-trips and is always UTC."""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

from peyto.features.keys import parse_target_key, target_key

START = datetime(2026, 1, 1, 14, 30, tzinfo=UTC)


def test_target_key_is_iso_utc() -> None:
    assert target_key(START) == "2026-01-01T14:30:00+00:00"


def test_target_key_converts_other_zones_to_utc() -> None:
    assert target_key(START.astimezone(ZoneInfo("America/Toronto"))) == target_key(START)


def test_parse_target_key_round_trips() -> None:
    assert parse_target_key(target_key(START)) == START


def test_naive_datetimes_are_rejected() -> None:
    with pytest.raises(ValueError):
        target_key(datetime(2026, 1, 1))
