"""The wire format of ``GET /v1/schedules``, shared by the API and every scheduler.

Pure data (pydantic only), so a scheduler image without a database driver can import it. A
field added here appears on both sides at once.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_serializer

from peyto.timegrid import format_duration, parse_duration

__all__ = ["RetrainRuleOut", "RuleKey", "Schedule", "SchedulesOut"]

RuleKey = tuple[str, str]  # (spec, rule name)


def _duration(value: Any) -> Any:
    return parse_duration(value) if isinstance(value, str) else value


class RetrainRuleOut(BaseModel):
    """The stored retrain rule a cron retrain entry fires with."""

    model_config = ConfigDict(frozen=True)

    rule: str
    strategy: Literal["full", "incremental"]
    promotion: str = "auto"
    budget: dict[str, int | float] | None = None
    replay: float | None = None
    window: str | None = None


class Schedule(BaseModel):
    """A scheduler-neutral entry of a spec's run or retrain rules.

    ``cron``/``timezone`` are the rule as written (``tick`` entries: every minute, UTC).
    ``grid``, ``grid_timezone`` and ``data_lag`` let a scheduler derive the due instants of an
    ``on: period`` rule itself (the days of a calendar grid come in ``SchedulesOut.calendars``);
    ``retrain`` is set on retrain entries.
    """

    model_config = ConfigDict(frozen=True)

    spec: str
    name: str
    cron: str
    timezone: str
    steps: tuple[str, ...]
    tick: bool
    kind: Literal["run", "retrain"] = Field(description="'run' or 'retrain'")
    grid: dict[str, Any]
    grid_timezone: str
    data_lag: Annotated[timedelta, BeforeValidator(_duration)]
    retrain: RetrainRuleOut | None = None

    @field_serializer("data_lag")
    def _lag_text(self, value: timedelta) -> str:
        return format_duration(value)

    @property
    def key(self) -> RuleKey:
        """The (spec, rule) this schedule's state is kept under."""
        return (self.spec, self.name)


class SchedulesOut(BaseModel):
    """Every schedule entry, and the listed days of each calendar a grid names (once)."""

    calendars: dict[str, list[date]]
    schedules: list[Schedule]
