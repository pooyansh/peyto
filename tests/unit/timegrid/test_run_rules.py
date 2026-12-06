from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from peyto.timegrid import FixedGrid, Period, RunRule, TimeConfig, deadline_for, run_times


def test_run_times_ten_minute_grid() -> None:
    g = FixedGrid(every=timedelta(minutes=10), tz="UTC")
    got = run_times(
        g,
        timedelta(minutes=2),
        datetime(2026, 12, 8, 10, 0, tzinfo=UTC),
        datetime(2026, 12, 8, 11, 0, tzinfo=UTC),
    )
    assert got == tuple(datetime(2026, 12, 8, 10, m, tzinfo=UTC) for m in (2, 12, 22, 32, 42, 52))


def test_deadline_for() -> None:
    origin = Period(
        datetime(2026, 12, 8, 10, 0, tzinfo=UTC), datetime(2026, 12, 8, 10, 10, tzinfo=UTC)
    )
    assert deadline_for(origin, timedelta(minutes=2), timedelta(minutes=5)) == datetime(
        2026, 12, 8, 10, 17, tzinfo=UTC
    )


def test_period_validation() -> None:
    with pytest.raises(ValueError):
        Period(datetime(2026, 1, 1), datetime(2026, 1, 2))
    with pytest.raises(ValueError):
        Period(datetime(2026, 1, 2, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC))


def test_run_rule_rejects_empty_steps() -> None:
    with pytest.raises(ValidationError):
        RunRule(name="a", steps=[], on="period")


def test_run_rule_requires_exactly_one_trigger() -> None:
    RunRule(name="a", steps=["x"], on="period")
    RunRule(name="a", steps=["x"], cron="0 * * * *")
    with pytest.raises(ValidationError):
        RunRule(name="a", steps=["x"])
    with pytest.raises(ValidationError):
        RunRule(name="a", steps=["x"], on="period", cron="0 * * * *")


FULL = {
    "timezone": "America/Toronto",
    "grid": {"kind": "fixed", "every": "10m"},
    "data_lag": "2m",
    "runs": [
        {
            "name": "intraday",
            "on": "period",
            "steps": ["materialize", "predict"],
            "deadline": "5m",
        },
        {"name": "evaluate", "cron": "0 * * * *", "steps": ["evaluate"]},
    ],
}


def test_time_config_parses_full_block() -> None:
    cfg = TimeConfig.model_validate(FULL)
    assert cfg.data_lag == timedelta(minutes=2)
    assert cfg.runs[0].deadline == timedelta(minutes=5)
    assert cfg.runs[1].deadline is None


def test_time_config_rejects_bad_timezone_and_extra_keys() -> None:
    with pytest.raises(ValidationError):
        TimeConfig.model_validate({**FULL, "timezone": "Mars/Base"})
    with pytest.raises(ValidationError):
        TimeConfig.model_validate({**FULL, "bogus": 1})
    with pytest.raises(ValidationError):
        RunRule.model_validate({"name": "a", "steps": [], "on": "period", "x": 1})
