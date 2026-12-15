"""The record of one showcase run: models tried, gate verdicts, timings and backfills.

``results.json`` is written after every step, so an interrupted run resumes where it stopped and
``showcase.report`` renders from it without touching the stack.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "BackfillRecord",
    "HorizonRow",
    "ImageRecord",
    "ModelRecord",
    "Results",
    "load_results",
    "save_results",
]

Verdict = Literal["promoted", "refused", "pending"]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HorizonRow(_Record):
    """Backtest accuracy of one model at one step ahead ``h``."""

    h: int
    n_cells: int
    wape: float | None
    mae: float | None


class ModelRecord(_Record):
    """One model tried: its spec version, backtest, training and promotion attempt."""

    label: str
    plugin: str
    params: dict[str, Any] = Field(default_factory=dict)
    spec_version: int | None = None
    backtest_job: str | None = None
    backtest_run: str | None = None
    train_job: str | None = None
    model_version: int | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    champion_metrics: dict[str, float] | None = None
    by_h: list[HorizonRow] = Field(default_factory=list)
    gate: dict[str, Any] | None = None
    verdict: Verdict = "pending"
    reasons: list[str] = Field(default_factory=list)
    backtest_seconds: float | None = None
    train_seconds: float | None = None


class ImageRecord(_Record):
    """A built model image."""

    plugin: str
    ref: str
    size_bytes: int | None = None
    build_seconds: float | None = None


class BackfillRecord(_Record):
    """One backfilled official forecast."""

    origin: datetime
    job: str
    model_version: int | None = None
    n_rows: int | None = None
    seconds: float | None = None


class Results(_Record):
    """Everything a showcase run learned about one dataset."""

    dataset: str
    spec: str
    done: dict[str, float] = Field(default_factory=dict)
    images: list[ImageRecord] = Field(default_factory=list)
    models: list[ModelRecord] = Field(default_factory=list)
    backfills: list[BackfillRecord] = Field(default_factory=list)
    promotions: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def model(self, label: str) -> ModelRecord | None:
        """The record named ``label``, if any."""
        return next((m for m in self.models if m.label == label), None)


def load_results(path: Path, *, dataset: str, spec: str) -> Results:
    """Read ``path``, or start an empty record for ``dataset`` when there is none."""
    if not path.exists():
        return Results(dataset=dataset, spec=spec)
    return Results.model_validate(json.loads(path.read_text(encoding="utf-8")))


def save_results(results: Results, path: Path) -> None:
    """Write ``results`` atomically (a crash never leaves half a file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(results.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(partial, path)
