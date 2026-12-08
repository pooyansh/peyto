"""LagSpec, validate_tz and the max_resolved_lag reference check."""

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import BaseModel, ValidationError

from peyto.timegrid import (
    DurationLag,
    FixedGrid,
    LagSpec,
    TimeConfig,
    TimeGrid,
    format_duration,
    max_resolved_lag,
    parse_duration,
    resolve_lag,
    validate_tz,
)


class Model(BaseModel):
    lags: list[LagSpec]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (3, 3),
        ({"every": "1d"}, DurationLag(timedelta(days=1))),
        (DurationLag(timedelta(hours=2)), DurationLag(timedelta(hours=2))),
    ],
)
def test_lagspec_accepts(raw: object, expected: object) -> None:
    assert Model.model_validate({"lags": [raw]}).lags == [expected]


@pytest.mark.parametrize(
    "raw",
    [
        0,
        -1,
        True,
        1.5,
        "3",
        {"every": "0m"},
        {"every": "x"},
        {"every": 5},
        {},
        {"every": "1d", "extra": 1},
        DurationLag(timedelta(0)),
    ],
)
def test_lagspec_rejects(raw: object) -> None:
    with pytest.raises(ValidationError):
        Model.model_validate({"lags": [raw]})


def test_lagspec_json_round_trip() -> None:
    model = Model(
        lags=[2, DurationLag(timedelta(days=1)), DurationLag(timedelta(minutes=90))],
    )
    dumped = model.model_dump(mode="json")
    assert dumped == {"lags": [2, {"every": "1d"}, {"every": "90m"}]}
    assert Model.model_validate(dumped) == model
    assert Model.model_validate_json(model.model_dump_json()) == model


@pytest.mark.parametrize(
    ("value", "text"),
    [(timedelta(days=2), "2d"), (timedelta(hours=36), "36h"), (timedelta(seconds=90), "90s")],
)
def test_format_duration_inverts_parse(value: timedelta, text: str) -> None:
    assert format_duration(value) == text
    assert parse_duration(text) == value


def test_format_duration_rejects_unrepresentable() -> None:
    with pytest.raises(ValueError):
        format_duration(timedelta(milliseconds=5))


def test_validate_tz_good_and_bad() -> None:
    assert str(validate_tz("America/Toronto")) == "America/Toronto"
    for bad in ("Mars/Base", "", "../etc/passwd"):
        with pytest.raises(ValueError, match="unknown time zone"):
            validate_tz(bad)


def test_time_config_uses_validate_tz() -> None:
    with pytest.raises(ValidationError, match="unknown time zone"):
        TimeConfig.model_validate(
            {"timezone": "Mars/Base", "grid": {}, "data_lag": "5m", "runs": []}
        )


def _reference_max_resolved_lag(
    grid: TimeGrid, lags: list[int | DurationLag], w: int, at: datetime
) -> int:
    """Reference implementation matching the corrected behavior.
    
    Integer lags are always k periods deep. Duration lags are computed exactly
    over every period in the 366-day scan window.
    """
    from bisect import bisect_left
    
    at_utc = at.astimezone(UTC)
    scan_start = at_utc - timedelta(days=366)
    
    # Integer lags: always k periods deep
    int_lags = [lag for lag in lags if isinstance(lag, int)]
    deepest = max(int_lags) if int_lags else 0
    
    # Duration lags: exact computation over all periods
    duration_lags = [lag.every for lag in lags if isinstance(lag, DurationLag)]
    if duration_lags:
        periods = grid.periods(scan_start, at_utc)
        starts = [p.start for p in periods]
        
        for every in duration_lags:
            for i, start in enumerate(starts):
                # Resolve the target time in local timezone
                target_local = start.astimezone(grid.tz) - every
                target_utc = target_local.astimezone(UTC)
                
                # Find where target would be in the sorted starts list
                j = bisect_left(starts, target_utc)
                
                # If target exists exactly, depth is i - j
                if j < len(starts) and starts[j] == target_utc:
                    deepest = max(deepest, i - j)
                # If target is in a gap, find the nearest period before it
                elif j > 0:
                    deepest = max(deepest, i - (j - 1))
    
    return deepest + w


@pytest.mark.parametrize("tz", ["UTC", "America/Toronto"])
@pytest.mark.parametrize(
    "grid_every", [timedelta(minutes=30), timedelta(hours=7), timedelta(days=1)]
)
def test_max_resolved_lag_matches_reference(tz: str, grid_every: timedelta) -> None:
    grid = FixedGrid(grid_every, tz)
    at = datetime(2026, 11, 20, 3, 7, tzinfo=UTC)  # window spans a DST change
    lags: list[int | DurationLag] = [
        5,
        DurationLag(timedelta(days=3)),
        DurationLag(timedelta(days=1)),
    ]
    assert max_resolved_lag(grid, lags, 4, at) == _reference_max_resolved_lag(grid, lags, 4, at)


def test_max_resolved_lag_without_lags_is_window() -> None:
    assert (
        max_resolved_lag(
            FixedGrid(timedelta(hours=1), "UTC"), [], 7, datetime(2026, 1, 1, tzinfo=UTC)
        )
        == 7
    )
