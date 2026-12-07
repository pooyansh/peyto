"""Load the spec a job runs against, and build its plugin."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import psycopg

from peyto.contracts import Forecaster
from peyto.jobqueue.client import Job
from peyto.plugins.discovery import discover_plugins
from peyto.specs.calendars import PostgresCalendarSource
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecStore
from peyto.timegrid import TimeGrid, build_grid

__all__ = ["backtest_config_hash", "build_plugin", "load_job_spec", "plugin_class"]


def load_job_spec(conn: psycopg.Connection[Any], job: Job) -> tuple[ForecastSpec, TimeGrid, int]:
    """The job's pinned spec version (latest if unpinned), its grid and the version used.

    Raises:
        ValueError: If the job has no spec.
        SpecNotFound: If the spec or version does not exist.
    """
    if job.spec_name is None:
        raise ValueError(f"{job.kind} job {job.id} has no spec_name")
    stored = SpecStore().get(conn, job.spec_name, job.spec_version)
    spec = stored.to_spec()
    grid = build_grid(spec.time.grid, spec.time.timezone, PostgresCalendarSource(conn))
    return spec, grid, stored.version


def plugin_class(spec: ForecastSpec) -> type[Forecaster]:
    """The installed plugin class the spec asks for.

    Raises:
        LookupError: If the plugin is not installed in this image.
    """
    installed = discover_plugins()
    cls = installed.get(spec.model.plugin)
    if cls is None:
        raise LookupError(f"plugin {spec.model.plugin!r} is not installed in this image")
    return cls


def build_plugin(cls: type[Forecaster], params: dict[str, Any]) -> Forecaster:
    """Instantiate ``cls`` with ``params`` validated by its ``params_schema``."""
    constructor: Any = cls
    instance: Forecaster = constructor(cls.params_schema.model_validate(params))
    return instance


def backtest_config_hash(spec: ForecastSpec) -> str:
    """sha256 of the canonical JSON of the backtest block plus the model block.

    Two specs with the same hash are scored identically, so a backtest of one is valid
    evidence for the other.
    """
    blob = {
        "backtest": spec.backtest.model_dump(mode="json"),
        "model": spec.model.model_dump(mode="json"),
    }
    text = json.dumps(blob, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
