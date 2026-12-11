"""job_durations: the warning text and the drain recommendation, without a database."""

from __future__ import annotations

import pytest

from peyto.monitor.checks.durations import (
    DurationStats,
    JobDurationsCheck,
    format_duration,
    observation_for,
    recommend_drain,
)


@pytest.mark.parametrize(
    "seconds,text",
    [
        (0, "0s"),
        (59.4, "59s"),
        (87.9999, "1m28s"),
        (90, "1m30s"),
        (852, "14m12s"),
        (3600, "1h00m"),
        (7380, "2h03m"),
    ],
)
def test_format_duration(seconds: float, text: str) -> None:
    assert format_duration(seconds) == text


@pytest.mark.parametrize(
    "p95,cap,expected",
    [(852, None, 1023), (852, 105, 105), (30, 105, 36), (0.5, None, 1)],
)
def test_recommend_drain_is_p95_plus_20_percent_capped(
    p95: float, cap: int | None, expected: int
) -> None:
    assert recommend_drain(p95, cap) == expected


def _stats(p95: float, **kw: float) -> DurationStats:
    return DurationStats(
        "experiment", "train", n=12, p50=300, p95=p95, max=900, preemptions=0, **kw
    )


def test_a_p95_above_the_drain_window_breaches_with_the_worker_message() -> None:
    obs = observation_for(_stats(852), drain=90, cap=None)
    assert obs.breached is True
    assert obs.key == "experiment/train"
    assert obs.value == 852
    assert obs.details["message"] == (
        "worker-exp: train p95 14m12s > drain 90s; these jobs are handed back on every "
        "deploy (see I-39 and I-23). Suggested drain_seconds: 1023"
    )
    assert obs.details["recommended_drain_seconds"] == 1023


def test_the_suggestion_respects_the_platform_cap() -> None:
    obs = observation_for(_stats(852), drain=90, cap=105)
    assert obs.breached is True
    assert "Suggested drain_seconds: 105 (the platform maximum)" in obs.details["message"]


def test_a_p95_within_the_window_does_not_breach() -> None:
    obs = observation_for(_stats(60), drain=90, cap=105)
    assert obs.breached is False
    assert "message" not in obs.details


def test_an_unknown_drain_window_reports_without_breaching() -> None:
    obs = observation_for(_stats(852), drain=None, cap=None)
    assert obs.breached is False
    assert obs.details["recommended_drain_seconds"] == 1023


def test_preemption_only_stats_have_no_value() -> None:
    stats = DurationStats("experiment", "train", n=0, p50=None, p95=None, max=None, preemptions=3)
    obs = observation_for(stats, drain=90, cap=None)
    assert obs.value is None and obs.breached is False
    assert obs.details["preemptions"] == 3


def test_from_env_reads_the_windows_and_the_platform_cap() -> None:
    check = JobDurationsCheck.from_env(
        {
            "PEYTO_DRAIN_SECONDS_EXPERIMENT": "90",
            "PEYTO_DRAIN_SECONDS_INFERENCE": "30",
            "PEYTO_DRAIN_MAX_SECONDS": "105",
        }
    )
    assert check.drain == {"experiment": 90, "inference": 30}
    assert check.cap == 105
    assert JobDurationsCheck.from_env({}).drain == {}
