"""Lineage: run events behind a ``LineageEmitter`` port, with file and OpenLineage adapters.

Importing this package does not import the OpenLineage client; only building a file or HTTP
emitter does (``lineage`` extra).
"""

from peyto.lineage.factory import (
    DEFAULT_NAMESPACE,
    FILE_DIR_ENV,
    NAMESPACE_ENV,
    URL_ENV,
    emitter_from_env,
    job_namespace,
)
from peyto.lineage.port import (
    DatasetRef,
    EventType,
    FailureHook,
    ForecastManifest,
    LineageEmitter,
    NoopEmitter,
    ParentRun,
    RunEvent,
)

__all__ = [
    "DEFAULT_NAMESPACE",
    "FILE_DIR_ENV",
    "NAMESPACE_ENV",
    "URL_ENV",
    "DatasetRef",
    "EventType",
    "FailureHook",
    "ForecastManifest",
    "LineageEmitter",
    "NoopEmitter",
    "ParentRun",
    "RunEvent",
    "emitter_from_env",
    "job_namespace",
]
