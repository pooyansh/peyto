"""Decay-triggered retrain (RET-1, RET-5) and the auto-promotion that follows it.

Trigger
    A retrain rule with ``on: {skill_below, for_origins}`` fires when the newest
    ``for_origins`` evaluated origins of its spec all have ``skill_vs_snaive`` below the
    threshold. The skill per origin comes from ``monitoring.origin_skill`` (written by the
    ``evaluate`` runs; the latest run that scored an origin wins), and only origins that

    * the current champion's version forecast (after a promotion the old model's origins no
      longer count, so a fresh champion gets ``for_origins`` origins of its own), and
    * have fully matured (every horizon of every series scored)

    count. An origin without a skill never counts as bad.

Action
    A chain ``[backtest, train]`` (purpose ``adhoc``) is created through the job queue as
    ``api_role`` (``create_chain``, no HTTP). The train job's payload carries the rule's
    ``strategy``, ``budget``, ``replay`` and ``window`` (the train handler honours the window,
    which closes I-15 for decay triggers), the rule name, and its ``promotion`` mode. The
    backtest step gets the same payload, so the backtest evidence is of the model that gets
    trained (the gate also rejects a backtest run on another window). The chain
    key is ``retrain:<spec>:<rule>:<last evaluated origin>``, so a rule fires at most once per
    last origin however often the monitor cycles.

RET-5
    One retrain per spec at a time: nothing is submitted while a retrain job of the spec is
    PENDING or RUNNING. When several rules fire in one cycle a ``full`` rule wins over an
    ``incremental`` one (ties: the first in the spec). Every skipped rule is recorded once per
    ``(rule, last origin)`` as a ``retrain_superseded`` row in ``monitoring.data_checks``
    (``key`` = ``<rule>:<last origin>``, ``details.reason`` = ``full_wins`` or ``in_flight``).

Auto-promotion
    A finished train job whose rule says ``promotion: auto`` is promoted by the monitor loop,
    through the normal promotion service and the full gate (worker backtest evidence, beating
    seasonal-naive and the champion on the same origins, conformance), with the approver
    ``system:auto`` recorded in ``core.promotions``. ``PEYTO_AUTO_PROMOTION`` (default on)
    switches it off: the challenger then waits for a human like an ``approve`` rule. Each
    trained version is looked at once; the outcome (``promoted``, ``gate_failed`` or ``error``)
    is a ``retrain_promotion`` row in ``monitoring.data_checks`` (``key`` = ``v<version>``).
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import psycopg
from pydantic import ValidationError

from peyto.jobqueue.chains import create_chain
from peyto.monitor.sink import MetricsSink
from peyto.promotion import service
from peyto.promotion.evidence import GateSetupError, assemble_evidence
from peyto.promotion.gate import evaluate as evaluate_gate
from peyto.registry import ALIAS_CHAMPION, ModelRegistry, VersionNotFound
from peyto.registry.settings import FALSE_VALUES
from peyto.specs import loading
from peyto.specs.model import ForecastSpec, RetrainRule
from peyto.specs.store import SpecStore, SpecVersion
from peyto.timegrid import format_duration, last_complete, to_utc

__all__ = [
    "AUTO_APPROVER",
    "AUTO_PROMOTION_ENV",
    "RETRAIN_SUBMITTER",
    "DecayRetrain",
    "auto_promotion_enabled",
    "decayed",
    "recent_origin_skills",
]

log = logging.getLogger(__name__)

AUTO_PROMOTION_ENV = "PEYTO_AUTO_PROMOTION"
AUTO_APPROVER = "system:auto"
RETRAIN_SUBMITTER = "system:decay"
CHECK_SUPERSEDED = "retrain_superseded"
CHECK_TRIGGERED = "retrain_triggered"
CHECK_PROMOTION = "retrain_promotion"
KEY_PREFIX = "retrain"
LOOKBACK_DAYS = 14  # finished retrains older than this are not considered for promotion

Skill = tuple[datetime, float | None]

_SKILL_SQL = (
    "SELECT origin, skill FROM ("
    " SELECT DISTINCT ON (origin) origin, skill, fully_matured FROM monitoring.origin_skill"
    " WHERE spec = %s AND model_version = %s ORDER BY origin, as_of DESC) latest"
    " WHERE fully_matured ORDER BY origin DESC LIMIT %s"
)
_CHAIN_EXISTS_SQL = "SELECT 1 FROM core.chains WHERE idempotency_key = %s"
_IN_FLIGHT_SQL = (
    "SELECT 1 FROM core.jobs WHERE spec_name = %s AND starts_with(idempotency_key, %s)"
    " AND state IN ('PENDING', 'RUNNING') LIMIT 1"
)
_RECORDED_SQL = (
    "SELECT 1 FROM monitoring.data_checks WHERE spec = %s AND check_name = %s AND key = %s LIMIT 1"
)
_UNPROMOTED_SQL = (
    "SELECT j.spec_name, j.payload ->> 'rule', (r.manifest -> 'train' ->> 'model_version')::int"
    " FROM core.jobs j JOIN core.runs r ON r.job_id = j.id AND r.attempt = j.attempts"
    " WHERE j.kind = 'train' AND j.state = 'SUCCEEDED' AND r.outcome = 'SUCCEEDED'"
    " AND starts_with(j.idempotency_key, %s) AND j.payload ->> 'promotion' = 'auto'"
    " AND j.finished_at > %s - make_interval(days => %s)"
    " AND r.manifest -> 'train' ? 'model_version'"
    " AND NOT EXISTS (SELECT 1 FROM monitoring.data_checks c WHERE c.spec = j.spec_name"
    " AND c.check_name = %s AND c.key = 'v' || (r.manifest -> 'train' ->> 'model_version'))"
    " ORDER BY j.finished_at"
)


def auto_promotion_enabled(env: Mapping[str, str] | None = None) -> bool:
    """``PEYTO_AUTO_PROMOTION``: on unless set to a false value (0, false, no, off)."""
    source = os.environ if env is None else env
    return source.get(AUTO_PROMOTION_ENV, "1").strip().lower() not in FALSE_VALUES


def recent_origin_skills(
    conn: psycopg.Connection[Any], spec: str, model_version: int, n: int
) -> list[Skill]:
    """The ``n`` newest fully matured origins ``model_version`` forecast, newest first.

    Reads ``monitoring.origin_skill``; where several evaluate runs scored an origin, the one
    with the latest ``as_of`` counts, and it only counts when every cell of the origin had
    matured by then. An origin forecast by another model version is not the champion's.
    """
    rows = conn.execute(_SKILL_SQL, (spec, model_version, n)).fetchall()
    return [(to_utc(origin), None if skill is None else float(skill)) for origin, skill in rows]


def decayed(skills: list[Skill], skill_below: float, for_origins: int) -> bool:
    """Whether the ``for_origins`` newest origins all have a skill below the threshold."""
    if len(skills) < for_origins:
        return False
    return all(skill is not None and skill < skill_below for _, skill in skills[:for_origins])


@dataclass(frozen=True)
class _Fired:
    rule: RetrainRule
    last_origin: datetime

    @property
    def key(self) -> str:
        return f"{self.rule.name}:{self.last_origin.isoformat()}"


def _chain_key(spec: str, fired: _Fired) -> str:
    return f"{KEY_PREFIX}:{spec}:{fired.key}"


def _winner(fired: list[_Fired]) -> _Fired:
    """A ``full`` rule wins over an ``incremental`` one; ties go to the first in the spec."""
    return next((f for f in fired if f.rule.strategy == "full"), fired[0])


def _train_payload(rule: RetrainRule, last_origin: datetime) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "retrain": True,
        "trigger": "decay",
        "rule": rule.name,
        "last_origin": last_origin.isoformat(),
        "strategy": rule.strategy,
        "promotion": rule.promotion,
    }
    if rule.budget is not None:
        payload["budget"] = rule.budget
    if rule.replay is not None:
        payload["replay"] = rule.replay
    if rule.window is not None:
        payload["window"] = rule.window if rule.window == "all" else format_duration(rule.window)
    return payload


class DecayRetrain:
    """Fires decay retrains and auto-promotes their results; one ``run_cycle`` per monitor cycle.

    Args:
        sink: Receives the ``retrain_*`` rows (``monitor_role``).
        connect_actions: Opens a connection as ``api_role`` (the control plane: chains, jobs and
            promotions); autocommit.
        registry: Writable model registry: names the champion whose origins count, and
            auto-promotion moves its aliases.
        auto_promotion: Whether ``promotion: auto`` rules may promote (``PEYTO_AUTO_PROMOTION``).
    """

    def __init__(
        self,
        sink: MetricsSink,
        connect_actions: Callable[[], psycopg.Connection[Any]],
        registry: ModelRegistry,
        *,
        auto_promotion: bool = True,
    ) -> None:
        self._sink = sink
        self._connect = connect_actions
        self._registry = registry
        self._auto = auto_promotion

    def run_cycle(self, conn: psycopg.Connection[Any], now: datetime) -> None:
        """Check every stored spec's decay rules, then promote finished ``auto`` retrains.

        A failing spec is logged and skipped; ``conn`` is read-only (``monitor_role``).
        """
        for version in SpecStore().list(conn):
            try:
                self._spec_cycle(conn, version, now)
            except Exception:  # one broken spec must not stop the others
                log.exception("decay check failed for spec %s", version.name)
        try:
            self._promote_finished(conn, now)
        except Exception:  # retried next cycle: nothing is recorded before it completes
            log.exception("auto-promotion failed")

    def _spec_cycle(
        self, conn: psycopg.Connection[Any], version: SpecVersion, now: datetime
    ) -> None:
        try:
            spec = version.to_spec()
        except ValidationError:
            log.warning("decay check skips spec %s: stored content is invalid", version.name)
            return
        fired = self._fired(conn, spec)
        if not fired:
            return
        winner = _winner(fired)
        for loser in (f for f in fired if f is not winner):
            self._record_skipped(conn, spec, loser, winner, "full_wins", now)
        if conn.execute(_CHAIN_EXISTS_SQL, (_chain_key(spec.metadata.name, winner),)).fetchone():
            return
        in_flight = conn.execute(_IN_FLIGHT_SQL, (spec.metadata.name, f"{KEY_PREFIX}:")).fetchone()
        if in_flight:
            self._record_skipped(conn, spec, winner, winner, "in_flight", now)
            return
        self._submit(conn, version, spec, winner, now)

    def _fired(self, conn: psycopg.Connection[Any], spec: ForecastSpec) -> list[_Fired]:
        name = spec.metadata.name
        champion = self._registry.resolve(name, ALIAS_CHAMPION)
        if champion is None:
            return []
        fired: list[_Fired] = []
        for rule in spec.retrain or []:
            if rule.on is None:
                continue
            skills = recent_origin_skills(conn, name, champion, rule.on.for_origins)
            if decayed(skills, rule.on.skill_below, rule.on.for_origins):
                fired.append(_Fired(rule, skills[0][0]))
        return fired

    def _record_skipped(
        self,
        conn: psycopg.Connection[Any],
        spec: ForecastSpec,
        skipped: _Fired,
        by: _Fired,
        reason: str,
        now: datetime,
    ) -> None:
        name = spec.metadata.name
        if conn.execute(_RECORDED_SQL, (name, CHECK_SUPERSEDED, skipped.key)).fetchone():
            return
        self._sink.write_data_check(
            name,
            CHECK_SUPERSEDED,
            now,
            key=skipped.key,
            details={
                "reason": reason,
                "strategy": skipped.rule.strategy,
                "by": by.rule.name,
                "by_strategy": by.rule.strategy,
            },
        )
        log.info("retrain %s/%s superseded (%s)", name, skipped.rule.name, reason)

    def _submit(
        self,
        conn: psycopg.Connection[Any],
        version: SpecVersion,
        spec: ForecastSpec,
        fired: _Fired,
        now: datetime,
    ) -> None:
        name = spec.metadata.name
        grid = loading.spec_grid(conn, spec)
        origin = last_complete(grid, now, spec.time.data_lag).start
        payload = _train_payload(fired.rule, fired.last_origin)
        with contextlib.closing(self._connect()) as actions:
            result = create_chain(
                actions,
                spec_name=name,
                steps=["backtest", "train"],
                grid=grid,
                data_lag=spec.time.data_lag,
                origin=origin,
                purpose="adhoc",
                submitted_by=RETRAIN_SUBMITTER,
                chain_key=_chain_key(name, fired),
                spec_version=version.version,
                # The same payload for both steps: the backtest that becomes the gate's evidence
                # must use the window, strategy, budget and replay of the model being trained.
                step_payloads={"backtest": payload, "train": payload},
            )
        self._sink.write_data_check(
            name,
            CHECK_TRIGGERED,
            now,
            key=fired.key,
            details={"chain_id": str(result.chain_id), "strategy": fired.rule.strategy},
        )
        log.info("decay retrain %s/%s submitted: chain %s", name, fired.rule.name, result.chain_id)

    def _promote_finished(self, conn: psycopg.Connection[Any], now: datetime) -> None:
        if not self._auto:
            return
        rows = conn.execute(
            _UNPROMOTED_SQL, (f"{KEY_PREFIX}:", now, LOOKBACK_DAYS, CHECK_PROMOTION)
        ).fetchall()
        for spec_name, rule, model_version in rows:
            outcome, details = self._promote(spec_name, rule, model_version, self._registry)
            self._sink.write_data_check(
                spec_name,
                CHECK_PROMOTION,
                now,
                key=f"v{model_version}",
                value=1.0 if outcome == "promoted" else 0.0,
                details={"outcome": outcome, "rule": rule, **details},
            )

    def _promote(
        self, spec_name: str, rule: str, version: int, registry: ModelRegistry
    ) -> tuple[str, dict[str, Any]]:
        """Run the full gate with approver ``system:auto`` and promote when it passes."""
        with contextlib.closing(self._connect()) as actions:
            try:
                config, evidence = assemble_evidence(actions, registry, spec_name, version)
                gate = evaluate_gate(config, evidence, approver=AUTO_APPROVER)
                if not gate.passed:
                    return "gate_failed", {"reasons": list(gate.reasons)}
                record = service.promote(
                    actions,
                    registry,
                    spec_name,
                    version,
                    actor=AUTO_APPROVER,
                    reason=f"auto-promotion after decay retrain {rule}",
                    gate=gate,
                )
            except (
                service.GateFailed,
                service.PromotionError,
                GateSetupError,
                VersionNotFound,
            ) as exc:
                log.warning("auto-promotion of %s v%s failed: %s", spec_name, version, exc)
                return "error", {"error": str(exc)}
        log.info("auto-promoted %s v%s (audit %s)", spec_name, version, record.id)
        return "promoted", {"promotion_id": str(record.id)}
