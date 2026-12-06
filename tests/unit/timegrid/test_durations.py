from datetime import timedelta

import pytest

from peyto.timegrid import parse_duration


@pytest.mark.parametrize(
    "text,expected",
    [
        ("10m", timedelta(minutes=10)),
        ("2h", timedelta(hours=2)),
        ("1d", timedelta(days=1)),
        ("90s", timedelta(seconds=90)),
    ],
)
def test_parse_duration_valid(text: str, expected: timedelta) -> None:
    assert parse_duration(text) == expected


@pytest.mark.parametrize("text", ["0m", "5x", "", "-1m", "m", "1.5h"])
def test_parse_duration_invalid_raises(text: str) -> None:
    with pytest.raises(ValueError):
        parse_duration(text)
