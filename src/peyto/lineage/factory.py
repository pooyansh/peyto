"""Build the configured emitter from the environment."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from peyto.lineage.port import FailureHook, LineageEmitter, NoopEmitter

__all__ = [
    "DEFAULT_NAMESPACE",
    "FILE_DIR_ENV",
    "NAMESPACE_ENV",
    "URL_ENV",
    "emitter_from_env",
    "job_namespace",
]

URL_ENV = "OPENLINEAGE_URL"
FILE_DIR_ENV = "OPENLINEAGE_FILE_DIR"
NAMESPACE_ENV = "OPENLINEAGE_NAMESPACE"
DEFAULT_NAMESPACE = "forecast-platform"


def job_namespace(env: Mapping[str, str] | None = None) -> str:
    """``OPENLINEAGE_NAMESPACE`` (default ``forecast-platform``)."""
    source = os.environ if env is None else env
    return source.get(NAMESPACE_ENV) or DEFAULT_NAMESPACE


def emitter_from_env(
    env: Mapping[str, str] | None = None, *, on_failure: FailureHook | None = None
) -> LineageEmitter:
    """The emitter the environment selects.

    ``OPENLINEAGE_URL`` selects HTTP (Marquez); otherwise ``OPENLINEAGE_FILE_DIR`` selects JSON
    lines in that directory; with neither, lineage is off (:class:`NoopEmitter`).

    Args:
        env: Environment to read; defaults to ``os.environ``.
        on_failure: Optional ``(event, error)`` callback for failed deliveries.

    Raises:
        ImportError: If an emitter is configured but the ``lineage`` extra is not installed.
    """
    source = os.environ if env is None else env
    namespace = job_namespace(source)
    if url := source.get(URL_ENV):
        from peyto.lineage.emitters import OpenLineageEmitter

        return OpenLineageEmitter(url, namespace, on_failure=on_failure)
    if directory := source.get(FILE_DIR_ENV):
        from peyto.lineage.emitters import FileEmitter

        return FileEmitter(Path(directory), namespace, on_failure=on_failure)
    return NoopEmitter()
