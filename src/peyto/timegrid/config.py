"""Pydantic models for a spec's time block."""

from __future__ import annotations

from datetime import timedelta
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

from peyto.timegrid.durations import parse_duration

__all__ = ["Duration", "RunRule", "TimeConfig"]


def _to_timedelta(v: Any) -> Any:
    return parse_duration(v) if isinstance(v, str) else v


# Parsed from "10m"-style strings at validation time; stored as a timedelta.
Duration = Annotated[timedelta, BeforeValidator(_to_timedelta)]


class RunRule(BaseModel):
    """When and what to run; exactly one of ``on`` / ``cron``."""

    model_config = ConfigDict(extra="forbid")

    name: str
    steps: Annotated[list[str], Field(min_length=1)]
    deadline: Duration | None = None
    on: Literal["period"] | None = None
    cron: str | None = None

    @model_validator(mode="after")
    def _exactly_one_trigger(self) -> RunRule:
        if (self.on is None) == (self.cron is None):
            raise ValueError("exactly one of 'on' or 'cron' is required")
        return self


class TimeConfig(BaseModel):
    """A spec's time model."""

    model_config = ConfigDict(extra="forbid")

    timezone: str
    grid: dict[str, Any]
    data_lag: Duration
    runs: list[RunRule]

    @field_validator("timezone")
    @classmethod
    def _valid_zone(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (KeyError, ValueError, OSError) as exc:
            raise ValueError(f"unknown time zone {v!r}") from exc
        return v
