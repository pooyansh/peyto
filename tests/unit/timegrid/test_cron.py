"""The minimal cron expander: syntax, field semantics and DST behaviour."""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

from peyto.timegrid import CronError, cron_times, parse_cron

TORONTO = ZoneInfo("America/Toronto")


def _utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


@pytest.mark.parametrize(
    "expr",
    [
        "",
        "* * * *",
        "* * * * * *",
        "60 * * * *",
        "* 24 * * *",
        "* * 0 * *",
        "*/0 * * * *",
        "5-1 * * * *",
        "a * * * *",
        "0 \u00b2 * * *",
        "0 \u0663 * * *",
        "*/\u00b2 * * * *",
        "* * * 13 *",
        "* * * * 8",
    ],
)
def test_parse_cron_rejects_invalid(expr: str) -> None:
    with pytest.raises(CronError):
        parse_cron(expr)


def test_every_minute_in_window_is_half_open() -> None:
    out = cron_times("* * * * *", "UTC", _utc(2026, 1, 1, 0, 0), _utc(2026, 1, 1, 0, 3))
    assert [t.minute for t in out] == [0, 1, 2]


def test_start_is_rounded_up_to_the_minute() -> None:
    out = cron_times("* * * * *", "UTC", _utc(2026, 1, 1, 0, 0, 30), _utc(2026, 1, 1, 0, 3))
    assert [t.minute for t in out] == [1, 2]


def test_lists_ranges_and_steps() -> None:
    out = cron_times("0,30 9-10 * * *", "UTC", _utc(2026, 1, 1), _utc(2026, 1, 2))
    assert [(t.hour, t.minute) for t in out] == [(9, 0), (9, 30), (10, 0), (10, 30)]
    out = cron_times("*/20 0 * * *", "UTC", _utc(2026, 1, 1), _utc(2026, 1, 2))
    assert [t.minute for t in out] == [0, 20, 40]
    out = cron_times("10-30/10 0 * * *", "UTC", _utc(2026, 1, 1), _utc(2026, 1, 2))
    assert [t.minute for t in out] == [10, 20, 30]


def test_weekday_range_runs_monday_to_friday() -> None:
    out = cron_times("0 20 * * 1-5", "UTC", _utc(2026, 12, 7), _utc(2026, 12, 14))  # Mon..Sun
    assert [t.day for t in out] == [7, 8, 9, 10, 11]


def test_sunday_is_zero_or_seven() -> None:
    a = cron_times("0 0 * * 0", "UTC", _utc(2026, 12, 7), _utc(2026, 12, 14))
    b = cron_times("0 0 * * 7", "UTC", _utc(2026, 12, 7), _utc(2026, 12, 14))
    assert a == b and [t.day for t in a] == [13]


def test_day_of_month_or_weekday_when_both_restricted() -> None:
    out = cron_times("0 0 1 * 1", "UTC", _utc(2026, 12, 1), _utc(2026, 12, 15))
    assert [t.day for t in out] == [1, 7, 14]


def test_expression_is_evaluated_in_the_zone() -> None:
    out = cron_times("0 9 * * *", "America/Toronto", _utc(2026, 12, 7), _utc(2026, 12, 8))
    assert out == (_utc(2026, 12, 7, 14, 0),)  # EST = UTC-5


def test_spring_forward_skips_the_missing_local_time() -> None:
    # 2026-03-08: 02:00-03:00 does not exist in Toronto.
    out = cron_times("30 2 * * *", "America/Toronto", _utc(2026, 3, 7), _utc(2026, 3, 10))
    assert [t.astimezone(TORONTO).day for t in out] == [7, 9]


def test_spring_forward_keeps_local_wall_time_across_offset_change() -> None:
    out = cron_times("0 9 * * *", "America/Toronto", _utc(2026, 3, 7), _utc(2026, 3, 10))
    assert [t.hour for t in out] == [14, 13, 13]  # EST then EDT


def test_fall_back_fires_once_in_the_repeated_hour() -> None:
    # 2026-11-01: 01:00-02:00 happens twice in Toronto.
    out = cron_times("30 1 * * *", "America/Toronto", _utc(2026, 10, 31), _utc(2026, 11, 3))
    assert out == (_utc(2026, 10, 31, 5, 30), _utc(2026, 11, 1, 5, 30), _utc(2026, 11, 2, 6, 30))


def test_limit_caps_results() -> None:
    out = cron_times("* * * * *", "UTC", _utc(2026, 1, 1), _utc(2026, 1, 2), limit=5)
    assert len(out) == 5


def test_naive_window_is_rejected() -> None:
    with pytest.raises(ValueError):
        cron_times("* * * * *", "UTC", datetime(2026, 1, 1), _utc(2026, 1, 2))
