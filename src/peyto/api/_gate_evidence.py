"""Assemble promotion-gate evidence for a registered model version (private to the API).

This module is the single seam M6 replaces. Today nothing records backtest results as a
platform run, so the evidence is read from what registration leaves on the version:

Placeholder sources (until M6 workers record backtest evidence)
    * Backtest scores come from the version's registry *metrics* (filesystem ``version.json``
      ``metrics``; MLflow run metrics): ``skill_vs_snaive``, ``wape`` and optionally
      ``event_window_error`` and ``coverage80``.
    * Backtest identity comes from version *tags*: ``backtest_state`` (must be ``SUCCEEDED``;
      absent means no backtest), ``backtest_spec_version`` and ``backtest_config_hash``
      (default to the version's own ``spec_version`` / ``spec_hash`` tags).
    * Conformance comes from the ``conformance`` tag (``passed`` is the only passing value);
      it is never run per request.
    * The author is the ``submitted_by`` tag, else the spec version's ``submitted_by``.
    * The champion is re-scored from its own recorded metrics (``wape``,
      ``event_window_error``), not re-run on the challenger's origins; a champion without a
      recorded ``wape`` gets ``nan`` so the comparison fails instead of passing silently.

Genuine sources: plugin installation (:func:`peyto.registry.runnable` against the installed
plugins), manifest tags, and the gate config / events / quantiles from the stored spec.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import psycopg

from peyto.contracts import ArtifactManifest
from peyto.plugins.discovery import discover_plugins
from peyto.promotion.gate import (
    BacktestEvidence,
    ChampionEvidence,
    Evidence,
    GateConfig,
    LoadableEvidence,
)
from peyto.registry import ModelRegistry, ModelVersion, runnable
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecNotFound, SpecStore

__all__ = ["GateSetupError", "assemble_evidence", "version_problems"]

ALIAS_CHAMPION = "champion"
BACKTEST_OK_TAG = "backtest_state"
CONFORMANCE_TAG = "conformance"
CONFORMANCE_PASSED = "passed"
REQUIRED_TAGS = (
    "spec_name",
    "spec_version",
    "spec_hash",
    "plugin",
    "plugin_version",
    "feast_repo_sha",
    "image_tag",
)
DEFAULT_HORIZON = 1


class GateSetupError(Exception):
    """The gate cannot be configured (spec or its gate block is missing or invalid)."""


def _metrics(registry: ModelRegistry, version: ModelVersion) -> Mapping[str, float]:
    """Recorded metrics of a version; empty when the registry does not expose them."""
    version_dir = getattr(registry, "_version_dir", None)
    if callable(version_dir):  # FilesystemRegistry
        path = Path(version_dir(version.name, version.number)) / "version.json"
        data = json.loads(path.read_text("utf-8"))
        return {k: float(v) for k, v in data.get("metrics", {}).items()}
    client = getattr(registry, "_client", None)  # MlflowRegistry
    if client is not None and version.run_id:
        mlflow_run = client.get_run(_mlflow_run_id(client, version))
        return {k: float(v) for k, v in mlflow_run.data.metrics.items()}
    return {}


def _mlflow_run_id(client: Any, version: ModelVersion) -> str:
    mv = client.get_model_version(version.name, str(version.number))
    return str(mv.run_id)


def version_problems(version: ModelVersion, horizon: int) -> list[str]:
    """Reasons ``version`` cannot run in this image (empty when it can)."""
    tags = version.tags
    artifact = ArtifactManifest(
        files={},
        plugin=tags.get("plugin", ""),
        plugin_version=tags.get("plugin_version", ""),
        params={},
    )
    return runnable(version, artifact, installed=discover_plugins(), horizon_requested=horizon)


def _backtest(version: ModelVersion, metrics: Mapping[str, float]) -> BacktestEvidence | None:
    tags = version.tags
    state = tags.get(BACKTEST_OK_TAG)
    if not state or "skill_vs_snaive" not in metrics or "wape" not in metrics:
        return None
    return BacktestEvidence(
        state=state,
        spec_version=int(tags.get("backtest_spec_version", tags.get("spec_version", "0"))),
        config_hash=tags.get("backtest_config_hash", tags.get("spec_hash", "")),
        skill=metrics["skill_vs_snaive"],
        wape=metrics["wape"],
        event_window_error=metrics.get("event_window_error"),
        coverage80=metrics.get("coverage80"),
    )


def _champion(registry: ModelRegistry, name: str, candidate: int) -> ChampionEvidence | None:
    number = registry.resolve(name, ALIAS_CHAMPION)
    if number is None or number == candidate:
        return None
    version = registry.get_version(name, number)
    metrics = _metrics(registry, version)
    return ChampionEvidence(
        version=number,
        wape=metrics.get("wape", math.nan),
        event_window_error=metrics.get("event_window_error"),
    )


def _load_spec(
    conn: psycopg.Connection[Any], version: ModelVersion
) -> tuple[ForecastSpec, str | None]:
    spec_name = version.tags.get("spec_name", "")
    try:
        number = int(version.tags["spec_version"])
        stored = SpecStore().get(conn, spec_name, number)
        spec = stored.to_spec()
    except (KeyError, ValueError, SpecNotFound) as exc:
        raise GateSetupError(
            f"spec {spec_name!r} version {version.tags.get('spec_version')!r} "
            f"of this model version is not registered: {exc}"
        ) from exc
    finally:
        conn.rollback()
    return spec, stored.submitted_by


def assemble_evidence(
    conn: psycopg.Connection[Any], registry: ModelRegistry, name: str, number: int
) -> tuple[GateConfig, Evidence]:
    """Gate config (from the spec) and evidence for a candidate version.

    Raises:
        VersionNotFound: If the model or version is unknown.
        GateSetupError: If the spec or its gate block cannot be loaded.
    """
    version = registry.get_version(name, number)
    spec, spec_author = _load_spec(conn, version)
    try:
        config = GateConfig.model_validate(spec.promotion.gate)
    except ValueError as exc:
        raise GateSetupError(f"spec promotion.gate is invalid: {exc}") from exc
    tags = version.tags
    metrics = _metrics(registry, version)
    missing = tuple(k for k in REQUIRED_TAGS if not tags.get(k))
    problems = version_problems(version, DEFAULT_HORIZON)
    evidence = Evidence(
        candidate_version=number,
        expected_spec_version=int(tags["spec_version"]),
        expected_config_hash=tags.get("spec_hash", ""),
        backtest=_backtest(version, metrics),
        champion=_champion(registry, name, number),
        loadable=LoadableEvidence(
            conformance_passed=tags.get(CONFORMANCE_TAG) == CONFORMANCE_PASSED,
            plugin_installed=not problems,
            missing_manifest_keys=missing,
        ),
        author=tags.get("submitted_by") or spec_author or "",
        has_events=spec.data.features.events is not None,
        has_quantiles=any(q != 0.5 for q in spec.model.quantiles),
    )
    return config, evidence
