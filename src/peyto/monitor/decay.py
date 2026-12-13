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
    trained (the gate also rejects a backtest run on another window). The chain key is
    ``retrain:<spec>:<rule>:<last evaluated origin>``, so a rule fires at most once per last
    origin however often the monitor cycles.

Ledger
    Every firing is a row of ``monitoring.retrains``, unique per ``(spec, rule, last_origin)``
    and always written with ``INSERT ... ON CONFLICT`` (no read-then-write), so cycles and
    restarts are idempotent. See ``db/migrations/080_monitoring.sql`` for the states.
    A cron retrain (``POST /v1/chains`` with ``retrain``) writes its own row, ``trigger = 'cron'``
    and ``last_origin`` = the scheduled instant, when the API creates the chain (I-27); from then
    on it is settled below exactly like a decay retrain.

RET-5
    One retrain per spec at a time: nothing is submitted while a retrain job of the spec is
    PENDING or RUNNING. When several rules fire in one cycle a ``full`` rule wins over an
    ``incremental`` one (ties: the first in the spec). Every skipped rule is recorded once as
    a ``superseded`` row (``reason`` = ``full_wins`` or ``in_flight``); once the spec is free
    that row becomes ``triggered`` when the rule still fires.

Auto-promotion
    A ``triggered`` retrain whose train finished is promoted by the monitor loop, through the
    normal promotion service and the full gate (worker backtest evidence, beating seasonal-naive
    and the champion on the same origins, conformance), with the approver ``system:auto``
    recorded in ``core.promotions``. It is promoted only when, at the moment the monitor first
    sees the finished train, ``PEYTO_AUTO_PROMOTION`` is on (default) AND the spec's current rule
    of that name still says ``promotion: auto``. Otherwise the row becomes ``skipped_disabled``
    for good: switching the flag on later never promotes old versions. A version that is already
    champion is recorded ``promoted`` without calling promote again. A failed gate is
    ``gate_failed`` (a human decides). A transient failure (registry 404, gate setup, promotion
    or database error) is ``error`` with ``attempts`` + 1 and is retried every cycle after an
    exponential backoff, up to ``MAX_ATTEMPTS`` attempts.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

import psycopg

from peyto.executor import container_backend
from peyto.executor.profiles import profiles_from_env
from peyto.jobqueue.chains import create_chain
from peyto.jobqueue.retrain import decay_chain_key, in_flight, retrain_payload
from peyto.monitor.checks.base import LoadedSpec
from peyto.placement import pin_fit_image
from peyto.plugins.catalog import PluginCatalog
from peyto.promotion import service
from peyto.promotion.evidence import GateSetupError, assemble_evidence
from peyto.promotion.gate import evaluate as evaluate_gate
from peyto.registry import ALIAS_CHAMPION, ModelRegistry, VersionNotFound
from peyto.registry.settings import FALSE_VALUES
from peyto.retrain import winner
from peyto.specs.model import ForecastSpec, RetrainRule
from peyto.timegrid import last_complete, to_utc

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
MAX_ATTEMPTS = 5  # a promotion that keeps failing is left to a human after this many tries
BACKOFF_BASE = timedelta(minutes=1)  # retry delay after attempt n: BACKOFF_BASE * 2 ** (n - 1)
BACKOFF_MAX = timedelta(hours=1)
LOOKBACK_DAYS = 14  # finished retrains older than this are not considered for promotion

Skill = tuple[datetime, float | None]

_SKILL_SQL = (
    "SELECT origin, skill FROM ("
    " SELECT DISTINCT ON (origin) origin, skill, fully_matured FROM monitoring.origin_skill"
    " WHERE spec = %s AND model_version = %s ORDER BY origin, as_of DESC) latest"
    " WHERE fully_matured ORDER BY origin DESC LIMIT %s"
)
_CHAIN_ID_SQL = "SELECT id FROM core.chains WHERE idempotency_key = %s"
_SUPERSEDED_SQL = (
    "INSERT INTO monitoring.retrains (spec, rule, last_origin, strategy, state, reason,"
    " created_at, updated_at) VALUES (%s, %s, %s, %s, 'superseded', %s, %s, %s)"
    " ON CONFLICT (spec, rule, last_origin) DO NOTHING"
)
# A superseded row becomes triggered when the rule gets its turn; any other state stays.
_TRIGGERED_SQL = (
    "INSERT INTO monitoring.retrains (spec, rule, last_origin, chain_id, strategy, state,"
    " created_at, updated_at) VALUES (%s, %s, %s, %s, %s, 'triggered', %s, %s)"
    " ON CONFLICT (spec, rule, last_origin) DO UPDATE SET chain_id = EXCLUDED.chain_id,"
    " state = 'triggered', reason = NULL, updated_at = EXCLUDED.updated_at"
    " WHERE monitoring.retrains.state = 'superseded'"
)
_PENDING_PROMOTION_SQL = (
    "SELECT r.spec, r.rule, r.last_origin, r.state, r.attempts, r.updated_at, r.trigger,"
    " (m.manifest -> 'train' ->> 'model_version')::int"
    " FROM monitoring.retrains r"
    " JOIN core.jobs j ON j.chain_id = r.chain_id AND j.kind = 'train' AND j.state = 'SUCCEEDED'"
    " JOIN core.runs m ON m.job_id = j.id AND m.attempt = j.attempts AND m.outcome = 'SUCCEEDED'"
    " WHERE r.state IN ('triggered', 'error') AND r.attempts < %s"
    " AND m.manifest -> 'train' ? 'model_version'"
    " AND j.finished_at > %s - make_interval(days => %s) ORDER BY j.finished_at"
)
_DECIDE_SQL = (
    "UPDATE monitoring.retrains SET state = %s, attempts = attempts + %s, last_error = %s,"
    " promotion_audit_id = %s, updated_at = %s"
    " WHERE spec = %s AND rule = %s AND last_origin = %s AND state IN ('triggered', 'error')"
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


def _chain_key(spec: str, fired: _Fired) -> str:
    return decay_chain_key(spec, fired.rule.name, fired.last_origin)


@dataclass(frozen=True)
class _Pending:
    """A ledger row whose train finished and whose promotion is not decided yet."""

    spec: str
    rule: str
    last_origin: datetime
    state: str
    attempts: int
    updated_at: datetime
    trigger: str
    version: int

    @property
    def key(self) -> tuple[str, str, datetime]:
        return (self.spec, self.rule, self.last_origin)


def _backoff(attempts: int) -> timedelta:
    delay: timedelta = BACKOFF_BASE * (2 ** (attempts - 1))
    return min(delay, BACKOFF_MAX)


class DecayRetrain:
    """Fires decay retrains and auto-promotes their results; one ``run_cycle`` per monitor cycle.

    Args:
        connect_actions: Opens a connection as ``api_role`` (the control plane: chains, jobs and
            promotions); autocommit.
        registry: Writable model registry: names the champion whose origins count, and
            auto-promotion moves its aliases.
        auto_promotion: Whether ``promotion: auto`` rules may promote (``PEYTO_AUTO_PROMOTION``).
        on_promoted: Hook called after each auto-promotion (lineage); see ``service.promote``.
    """

    def __init__(
        self,
        connect_actions: Callable[[], psycopg.Connection[Any]],
        registry: ModelRegistry,
        *,
        auto_promotion: bool = True,
        on_promoted: service.OnPromoted | None = None,
    ) -> None:
        self._on_promoted = on_promoted
        self._connect = connect_actions
        self._registry = registry
        self._auto = auto_promotion

    def run_cycle(
        self, conn: psycopg.Connection[Any], now: datetime, specs: Sequence[LoadedSpec]
    ) -> None:
        """Check every spec's decay rules, then settle finished retrains.

        ``specs`` is the cycle's stored specs. A failing spec is logged and skipped; ``conn``
        is ``monitor_role`` (autocommit): it reads, and writes ``monitoring.retrains``.
        """
        for loaded in specs:
            try:
                self._spec_cycle(conn, loaded, now)
            except Exception:  # one broken spec must not stop the others
                log.exception("decay check failed for spec %s", loaded.name)
        try:
            self._settle_finished(conn, {s.name: s.spec for s in specs}, now)
        except psycopg.Error:  # retried next cycle: nothing was decided before it failed
            log.exception("settling finished retrains failed")

    def _spec_cycle(self, conn: psycopg.Connection[Any], loaded: LoadedSpec, now: datetime) -> None:
        fired = self._fired(conn, loaded.spec)
        if not fired:
            return
        name = loaded.name
        top = winner(fired, lambda f: f.rule.strategy)
        for loser in (f for f in fired if f is not top):
            self._record_superseded(conn, name, loser, "full_wins", now)
        chain = conn.execute(_CHAIN_ID_SQL, (_chain_key(name, top),)).fetchone()
        if chain is not None:  # fired before: make sure the ledger knows (a crash can lose it)
            self._record_triggered(conn, name, top, chain[0], now)
            return
        if in_flight(conn, name):
            self._record_superseded(conn, name, top, "in_flight", now)
            return
        self._submit(conn, loaded, top, now)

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

    @staticmethod
    def _record_superseded(
        conn: psycopg.Connection[Any], spec: str, skipped: _Fired, reason: str, now: datetime
    ) -> None:
        cur = conn.execute(
            _SUPERSEDED_SQL,
            (spec, skipped.rule.name, skipped.last_origin, skipped.rule.strategy, reason, now, now),
        )
        if cur.rowcount == 1:
            log.info("retrain %s/%s superseded (%s)", spec, skipped.rule.name, reason)

    @staticmethod
    def _record_triggered(
        conn: psycopg.Connection[Any], spec: str, fired: _Fired, chain_id: UUID, now: datetime
    ) -> None:
        conn.execute(
            _TRIGGERED_SQL,
            (
                spec,
                fired.rule.name,
                fired.last_origin,
                chain_id,
                fired.rule.strategy,
                now,
                now,
            ),
        )

    def _fit_image(self, spec: ForecastSpec) -> str | None:
        """The image the retrain's fit runs in, pinned now (None: in-process).

        Raises:
            PlacementError: If the spec needs a container and none can run it; the retrain is
                not submitted this tick.
        """
        image = pin_fit_image(
            spec,
            PluginCatalog(self._connect),
            profiles_from_env(os.environ),
            container_backend=container_backend(os.environ),
        )
        return None if image is None else str(image)

    def _submit(
        self, conn: psycopg.Connection[Any], loaded: LoadedSpec, fired: _Fired, now: datetime
    ) -> None:
        name, spec = loaded.name, loaded.spec
        origin = last_complete(loaded.grid, now, spec.time.data_lag).start
        payload = retrain_payload(fired.rule, "decay", fired.last_origin)
        chain_key = _chain_key(name, fired)
        fit_image = self._fit_image(spec)
        with contextlib.closing(self._connect()) as actions:
            result = create_chain(
                actions,
                spec_name=name,
                # The same payload for both steps: the backtest that becomes the gate's
                # evidence must use the window, strategy, budget and replay of the model
                # being trained.
                steps={"backtest": payload, "train": payload},
                grid=loaded.grid,
                data_lag=spec.time.data_lag,
                origin=origin,
                purpose="adhoc",
                submitted_by=RETRAIN_SUBMITTER,
                chain_key=chain_key,
                job_keys={"backtest": f"{chain_key}:backtest", "train": f"{chain_key}:train"},
                spec_version=loaded.version,
                fit_image=fit_image,
            )
        self._record_triggered(conn, name, fired, result.chain_id, now)
        log.info("decay retrain %s/%s submitted: chain %s", name, fired.rule.name, result.chain_id)

    def _settle_finished(
        self, conn: psycopg.Connection[Any], specs: Mapping[str, ForecastSpec], now: datetime
    ) -> None:
        """Decide every retrain whose train has finished and that is due (not backing off)."""
        rows = conn.execute(_PENDING_PROMOTION_SQL, (MAX_ATTEMPTS, now, LOOKBACK_DAYS)).fetchall()
        for row in rows:
            pending = _Pending(*row)
            if pending.state == "error" and now < pending.updated_at + _backoff(pending.attempts):
                continue
            try:
                self._settle(conn, pending, specs.get(pending.spec), now)
            except Exception as exc:  # unattended retry boundary: never lose the row's state
                log.exception("settling retrain %s/%s failed", pending.spec, pending.rule)
                self._decide(conn, pending, "error", now, attempt=True, error=repr(exc))

    def _settle(
        self,
        conn: psycopg.Connection[Any],
        pending: _Pending,
        spec: ForecastSpec | None,
        now: datetime,
    ) -> None:
        if self._registry.resolve(pending.spec, ALIAS_CHAMPION) == pending.version:
            self._decide(conn, pending, "promoted", now)  # promoted elsewhere: nothing to do
            return
        if not self._auto_permitted(spec, pending.rule):
            self._decide(conn, pending, "skipped_disabled", now)
            return
        outcome, detail = self._promote(pending)
        self._decide(
            conn,
            pending,
            outcome,
            now,
            attempt=outcome == "error",
            error=detail if outcome in ("error", "gate_failed") else None,
            audit=detail if outcome == "promoted" else None,
        )

    def _auto_permitted(self, spec: ForecastSpec | None, rule_name: str) -> bool:
        """The flag is on and the spec's current rule of that name says ``promotion: auto``."""
        if not self._auto or spec is None:
            return False
        return any(r.name == rule_name and r.promotion == "auto" for r in spec.retrain or [])

    @staticmethod
    def _decide(
        conn: psycopg.Connection[Any],
        pending: _Pending,
        state: str,
        now: datetime,
        *,
        attempt: bool = False,
        error: str | None = None,
        audit: str | None = None,
    ) -> None:
        conn.execute(_DECIDE_SQL, (state, int(attempt), error, audit, now, *pending.key))

    def _promote(self, pending: _Pending) -> tuple[str, str]:
        """Run the full gate with approver ``system:auto`` and promote when it passes.

        Returns:
            ``(outcome, detail)``: ``promoted`` with the audit id, ``gate_failed`` with the
            reasons, or ``error`` with the message of a transient failure.
        """
        spec_name, version = pending.spec, pending.version
        with contextlib.closing(self._connect()) as actions:
            try:
                config, evidence = assemble_evidence(
                    actions,
                    self._registry,
                    spec_name,
                    version,
                    catalog=PluginCatalog(self._connect),
                    container_backend=container_backend(os.environ),
                )
                gate = evaluate_gate(config, evidence, approver=AUTO_APPROVER)
                if not gate.passed:
                    return "gate_failed", "; ".join(gate.reasons)
                record = service.promote(
                    actions,
                    self._registry,
                    spec_name,
                    version,
                    actor=AUTO_APPROVER,
                    reason=f"auto-promotion after {pending.trigger} retrain {pending.rule}",
                    gate=gate,
                    on_promoted=self._on_promoted,
                )
            except service.GateFailed as exc:
                return "gate_failed", str(exc)
            except (
                service.PromotionError,
                GateSetupError,
                VersionNotFound,
                psycopg.Error,
            ) as exc:
                log.warning("auto-promotion of %s v%s failed: %s", spec_name, version, exc)
                return "error", f"{type(exc).__name__}: {exc}"
        log.info("auto-promoted %s v%s (audit %s)", spec_name, version, record.id)
        return "promoted", str(record.id)
