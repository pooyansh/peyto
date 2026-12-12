"""Assemble promotion-gate evidence for a registered model version.

This module is the single seam between the gate and the evidence a version carries.

Sources
    * Backtest evidence is read from the record, not from copied tags: the train worker tags
      the version with ``backtest_run_id`` (the backtest job id) and ``config_hash`` (its
      backtest + model config), and this module loads that job's ``forecast.backtests`` row.
      The state is the backtest *job's* state (``SUCCEEDED`` means the job succeeded), the spec
      version and config hash come from the row (and the backtest must have run on the
      training window the version was fitted on: ``train_window`` tag vs the backtest run's
      ``window``, else it is no evidence), and the scores (``skill_vs_snaive``, ``wape``
      and optionally ``event_window_error``, ``coverage80``) from the row's metrics. A version
      without ``backtest_run_id`` (or whose row is missing) has no backtest evidence.
    * The champion is scored on the same origins as the candidate when the backtest row
      recorded ``champion_metrics`` for the current champion version. Otherwise it falls back
      to the champion's own registry metrics (``wape``, ``event_window_error``); a champion
      without a recorded ``wape`` gets ``nan`` so the comparison fails instead of passing
      silently.
    * Conformance comes from the ``conformance`` tag (``passed`` is the only passing value);
      it is never run per request.
    * The author is the ``submitted_by`` tag, else the spec version's ``submitted_by``.

Genuine sources: plugin installation (:func:`peyto.registry.runnable` against the installed
plugins), manifest tags, and the gate config / events / quantiles from the stored spec.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from peyto.plugins.discovery import discover_plugins
from peyto.promotion.gate import (
    BacktestEvidence,
    ChampionEvidence,
    Evidence,
    GateConfig,
    LoadableEvidence,
)
from peyto.registry import ALIAS_CHAMPION, ModelRegistry, ModelVersion, runnable
from peyto.registry.loader import tag_artifact
from peyto.specs.loading import load_spec
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecNotFound

if TYPE_CHECKING:
    from peyto.plugins.catalog import PluginCatalog

__all__ = ["GateSetupError", "assemble_evidence", "version_problems"]

BACKTEST_RUN_TAG = "backtest_run_id"
TRAIN_WINDOW_TAG = "train_window"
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


def version_problems(
    version: ModelVersion,
    horizon: int,
    *,
    catalog: PluginCatalog | None = None,
    container_backend: bool = False,
) -> list[str]:
    """Reasons ``version`` cannot run (empty when it can).

    A version without a ``model_image`` tag must have its plugin installed here; one with the tag
    runs in that image, so it needs the image active in ``catalog`` and a container backend.
    """
    return runnable(
        version,
        tag_artifact(version),
        installed=discover_plugins(),
        horizon_requested=horizon,
        catalog=catalog,
        container_backend=container_backend,
    )


_BACKTEST_SQL = (
    "SELECT j.state, b.spec_version, b.config_hash, b.metrics, b.champion_version,"
    " b.champion_metrics, r.manifest #>> '{backtest,window}' AS window"
    " FROM forecast.backtests b JOIN core.jobs j ON j.id = b.job_id"
    " LEFT JOIN core.runs r ON r.job_id = b.job_id AND r.attempt = b.attempt"
    " WHERE b.job_id = %s ORDER BY b.attempt DESC LIMIT 1"
)


@dataclass(frozen=True)
class _BacktestRecord:
    """The candidate's backtest as recorded, plus what it recorded about the champion."""

    evidence: BacktestEvidence
    champion_version: int | None
    champion_metrics: dict[str, float] | None


def _backtest(conn: psycopg.Connection[Any], version: ModelVersion) -> _BacktestRecord | None:
    """The backtest the version links to, or None when it has none or it is not evidence.

    Not evidence: the row is unusable, or the backtest ran on another training window than the
    one the version was fitted on (``train_window`` tag; versions registered without the tag
    are not checked). Such a backtest describes a different model.
    """
    try:
        job_id = UUID(version.tags.get(BACKTEST_RUN_TAG, ""))
    except ValueError:
        return None
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(_BACKTEST_SQL, (job_id,))
            row = cur.fetchone()
    finally:
        conn.rollback()
    if row is None:
        return None
    trained_on = version.tags.get(TRAIN_WINDOW_TAG)
    if trained_on is not None and row["window"] != trained_on:
        return None
    metrics: dict[str, float] = row["metrics"]
    if "skill_vs_snaive" not in metrics or "wape" not in metrics:
        return None
    evidence = BacktestEvidence(
        state=row["state"],
        spec_version=row["spec_version"],
        config_hash=row["config_hash"],
        skill=metrics["skill_vs_snaive"],
        wape=metrics["wape"],
        event_window_error=metrics.get("event_window_error"),
        coverage80=metrics.get("coverage80"),
    )
    return _BacktestRecord(evidence, row["champion_version"], row["champion_metrics"])


def _champion(
    registry: ModelRegistry, name: str, candidate: int, record: _BacktestRecord | None
) -> ChampionEvidence | None:
    number = registry.resolve(name, ALIAS_CHAMPION)
    if number is None or number == candidate:
        return None
    if record is not None and record.champion_version == number and record.champion_metrics:
        return _champion_evidence(number, record.champion_metrics)
    version = registry.get_version(name, number)
    return _champion_evidence(number, registry.metrics(version.name, version.number))


def _champion_evidence(number: int, metrics: Mapping[str, float]) -> ChampionEvidence:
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
        stored, spec = load_spec(conn, spec_name, number)
    except (KeyError, ValueError, SpecNotFound) as exc:
        raise GateSetupError(
            f"spec {spec_name!r} version {version.tags.get('spec_version')!r} "
            f"of this model version is not registered: {exc}"
        ) from exc
    finally:
        conn.rollback()
    return spec, stored.submitted_by


def assemble_evidence(
    conn: psycopg.Connection[Any],
    registry: ModelRegistry,
    name: str,
    number: int,
    *,
    catalog: PluginCatalog | None = None,
    container_backend: bool = False,
) -> tuple[GateConfig, Evidence]:
    """Gate config (from the spec) and evidence for a candidate version.

    ``catalog`` and ``container_backend`` decide whether a version trained in a model image can
    run (see :func:`version_problems`).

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
    record = _backtest(conn, version)
    missing = tuple(k for k in REQUIRED_TAGS if not tags.get(k))
    problems = version_problems(
        version, DEFAULT_HORIZON, catalog=catalog, container_backend=container_backend
    )
    evidence = Evidence(
        candidate_version=number,
        expected_spec_version=int(tags["spec_version"]),
        expected_config_hash=tags.get("config_hash", tags.get("spec_hash", "")),
        backtest=record.evidence if record else None,
        champion=_champion(registry, name, number, record),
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
