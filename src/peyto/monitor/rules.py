"""``monitoring.yaml`` and the ``RuleEngine``: one alert and one webhook post per breach (MON-4).

State lives in ``monitoring.alerts`` and ``monitoring.streaks`` (via an ``AlertStore``), so a
restarted monitor neither re-posts an open alert nor forgets one, and the consecutive-breach
count of a rule with ``for > 1`` carries on across restarts. The engine itself keeps no state.
"""

from __future__ import annotations

import logging
import operator
import os
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import psycopg
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from peyto.monitor.alerts import AlertPayload, AlertRecord, AlertStore, Notifier, NotifyError
from peyto.monitor.checks.base import Check, LoadedSpec, Observation
from peyto.monitor.sink import DataCheck, MetricsSink

__all__ = [
    "AlertRule",
    "ConfigError",
    "MonitoringConfig",
    "RuleEngine",
    "load_monitoring_config",
    "load_monitoring_file",
]

log = logging.getLogger(__name__)
_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_OPS: dict[str, Callable[[float, float], bool]] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
}
Op = Literal[">", ">=", "<", "<=", "==", "!="]


class ConfigError(ValueError):
    """``monitoring.yaml`` is malformed or references an unset environment variable."""


class AlertRule(BaseModel):
    """One alert rule.

    ``threshold`` (with ``op``, default ``>``) is compared to the observation's value; without
    one the check's own ``breached`` flag decides. ``for_`` (YAML ``for``) is the number of
    consecutive breaching cycles before the alert opens.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    name: str = Field(min_length=1)
    check: str = Field(min_length=1)
    op: Op | None = None
    threshold: float | None = None
    for_: int = Field(default=1, ge=1, alias="for")
    severity: Literal["info", "warning", "critical"] = "warning"
    webhook: str | None = None

    @model_validator(mode="after")
    def _op_needs_threshold(self) -> AlertRule:
        if self.op is not None and self.threshold is None:
            raise ValueError("'op' requires 'threshold'")
        return self

    def breached(self, obs: Observation) -> bool:
        """Whether ``obs`` breaches this rule."""
        if self.threshold is None or obs.value is None:
            return obs.breached
        return _OPS[self.op or ">"](obs.value, self.threshold)


class MonitoringConfig(BaseModel):
    """The whole file: a default ``webhook`` url, named ``webhooks``, and ``rules``."""

    model_config = ConfigDict(extra="forbid")

    webhook: str | None = None
    webhooks: dict[str, str] = Field(default_factory=dict)
    rules: list[AlertRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> MonitoringConfig:
        names = [r.name for r in self.rules]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"rule names must be unique, duplicated: {dupes}")
        unknown = sorted({r.webhook for r in self.rules if r.webhook} - set(self.webhooks))
        if unknown:
            raise ValueError(f"rules reference undefined webhooks: {unknown}")
        return self

    def url_for(self, rule: AlertRule) -> str | None:
        """The webhook url of ``rule`` (its named webhook, else the default), or None."""
        url = self.webhooks[rule.webhook] if rule.webhook else self.webhook
        return url or None


def _expand(value: Any, env: Mapping[str, str]) -> Any:
    if isinstance(value, str):

        def sub(m: re.Match[str]) -> str:
            found = env.get(m.group(1), m.group(2))
            if found is None:
                raise ConfigError(f"environment variable {m.group(1)} is not set")
            return found

        return _ENV.sub(sub, value)
    if isinstance(value, dict):
        return {k: _expand(v, env) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, env) for v in value]
    return value


def load_monitoring_config(text: str, env: Mapping[str, str] | None = None) -> MonitoringConfig:
    """Parse ``monitoring.yaml`` text, expanding ``${VAR}`` / ``${VAR:-default}`` in strings.

    Raises:
        ConfigError: On invalid YAML, an unset variable without default, or a schema error.
    """
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML: {exc}") from exc
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError("monitoring config must be a mapping")
    expanded = _expand(raw, os.environ if env is None else env)
    try:
        return MonitoringConfig.model_validate(expanded)
    except ValidationError as exc:
        raise ConfigError(str(exc)) from exc


def load_monitoring_file(path: Path, env: Mapping[str, str] | None = None) -> MonitoringConfig:
    """Read and parse a ``monitoring.yaml`` file (see ``load_monitoring_config``)."""
    return load_monitoring_config(path.read_text(encoding="utf-8"), env)


class _Streaks:
    """Consecutive-breach counts of one cycle, loaded from the store and written back as a diff.

    Only rules with ``for > 1`` are counted (a ``for: 1`` rule breaches at once); a count stops
    at ``for``, which is all that is needed to know the alert is due.
    """

    def __init__(self, stored: dict[tuple[str, str], int]) -> None:
        self._counts = dict(stored)
        self.changed: dict[tuple[str, str], int] = {}
        self.cleared: set[tuple[str, str]] = set()

    def advance(self, rule: AlertRule, key: str) -> int:
        """Count one more breaching cycle of ``(rule, key)``; the new count."""
        if rule.for_ == 1:
            return 1
        item = (rule.name, key)
        count = min(self._counts.get(item, 0) + 1, rule.for_)
        self._counts[item] = count
        self.changed[item] = count
        self.cleared.discard(item)
        return count

    def clear(self, rule: str, key: str) -> None:
        item = (rule, key)
        if self._counts.pop(item, None) is not None:
            self.changed.pop(item, None)
            self.cleared.add(item)

    def drop_keys_not_in(self, rule: str, seen: set[str]) -> None:
        """Forget the keys of ``rule`` that its check no longer reports."""
        for r, key in [i for i in self._counts if i[0] == rule and i[1] not in seen]:
            self.clear(r, key)

    def drop_rules_not_in(self, configured: set[str]) -> None:
        """Forget the counts of rules that are no longer configured."""
        for r, key in [i for i in self._counts if i[0] not in configured]:
            self.clear(r, key)


class RuleEngine:
    """Evaluates rules over observations and keeps alert state in an ``AlertStore``.

    A breach opens one alert and posts once; further breaches only advance ``last_seen``; a
    recovery (the rule no longer breached, or its key no longer reported by a check that ran)
    resolves it and posts once. A failed post is logged and retried every cycle until it
    succeeds; the alert state is never lost.

    Args:
        config: The loaded ``monitoring.yaml``.
        store: Alert state.
        notifier: Webhook delivery.
        sink: Receives every observation as a ``data_checks`` row (optional).
        clock: Returns the current time (injectable for tests).
    """

    def __init__(
        self,
        config: MonitoringConfig,
        store: AlertStore,
        notifier: Notifier,
        sink: MetricsSink | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._config = config
        self._store = store
        self._notifier = notifier
        self._sink = sink
        self._clock = clock

    def run_cycle(
        self,
        conn: psycopg.Connection[Any],
        checks: Iterable[Check],
        specs: Sequence[LoadedSpec],
    ) -> None:
        """Run ``checks`` over this cycle's ``specs`` (loaded once by the caller) and evaluate
        their observations; a failing check is logged and skipped (its alerts stay as they
        are)."""
        now = self._clock()
        observations: list[Observation] = []
        ran: set[str] = set()
        checks = list(checks)
        for check in checks:
            try:
                observations.extend(check.run(conn, now, specs))
            except Exception:  # one broken check must not stop the others
                log.exception("check %s failed", type(check).__name__)
            else:
                ran.update(check.names)
        self.evaluate(observations, ran, now, {n for c in checks for n in c.names})

    def evaluate(
        self,
        observations: list[Observation],
        ran: set[str] | None = None,
        now: datetime | None = None,
        registered: Collection[str] | None = None,
    ) -> None:
        """Record ``observations`` and update alerts.

        Args:
            observations: This cycle's measurements.
            ran: Metrics whose checks completed; an open alert whose key such a metric no
                longer reports is resolved. Default: the metrics present in ``observations``.
            now: The cycle's time (the one the checks ran at, which the data-check rows carry
                as ``as_of``); default the clock.
            registered: Every metric some check of this monitor can emit (running or not this
                cycle). The alerts of a rule whose metric is not among them resolve ("check not
                running"); a check that is registered but raised keeps its alerts. Default:
                unknown, so no alert resolves for that reason.
        """
        now = self._clock() if now is None else now
        ran = {o.check for o in observations} if ran is None else ran
        self._retry_undelivered()
        if self._sink is not None:
            self._sink.write_data_checks(
                [
                    DataCheck(o.spec, o.check, now, key=o.key, value=o.value, details=o.details)
                    for o in observations
                ]
            )
        open_by_rule: dict[str, dict[str, AlertRecord]] = {}
        for rec in self._store.open_alerts():
            open_by_rule.setdefault(rec.rule, {})[rec.key] = rec
        configured = {r.name for r in self._config.rules}
        streaks = _Streaks(self._store.streaks())
        for rule in self._config.rules:
            if rule.check in ran:
                matching = [o for o in observations if o.check == rule.check]
                self._apply(rule, matching, open_by_rule.get(rule.name, {}), streaks, now)
            elif registered is not None and rule.check not in registered:
                self._resolve_all(rule.name, open_by_rule, "check not running", now)
        for name in [n for n in open_by_rule if n not in configured]:
            self._resolve_all(name, open_by_rule, "rule removed", now)
        streaks.drop_rules_not_in(configured)
        self._store.save_streaks(streaks.changed, streaks.cleared, now)

    def _resolve_all(
        self, rule: str, open_by_rule: dict[str, dict[str, AlertRecord]], reason: str, now: datetime
    ) -> None:
        """Resolve every open alert of ``rule``, which can no longer evaluate."""
        for rec in open_by_rule.get(rule, {}).values():
            self._recover(rule, rec, None, now, reason)

    def _apply(
        self,
        rule: AlertRule,
        observations: list[Observation],
        open_alerts: dict[str, AlertRecord],
        streaks: _Streaks,
        now: datetime,
    ) -> None:
        seen = {o.key for o in observations}
        streaks.drop_keys_not_in(rule.name, seen)
        for obs in observations:
            if rule.breached(obs):
                if streaks.advance(rule, obs.key) >= rule.for_:
                    self._breach(rule, obs, obs.key in open_alerts, now)
            else:
                streaks.clear(rule.name, obs.key)
                if obs.key in open_alerts:
                    self._recover(rule.name, open_alerts[obs.key], obs.value, now)
        for key, rec in open_alerts.items():
            if key not in seen:
                self._recover(rule.name, rec, None, now)

    def _breach(self, rule: AlertRule, obs: Observation, is_open: bool, now: datetime) -> None:
        patch = {"value": obs.value, "context": obs.details}
        if is_open:
            self._store.touch(rule.name, obs.key, now, patch)
            return
        details = {
            "severity": rule.severity,
            "webhook": self._config.url_for(rule),
            "open_posted": False,
            "resolve_posted": False,
            "spec": obs.spec,  # "" for a cross-spec check; the API scopes alerts by it
            **patch,
        }
        record = AlertRecord(rule.name, obs.key, "open", now, now, None, details)
        if self._store.open(record):
            self._deliver(record, "open")

    def _recover(
        self, rule: str, rec: AlertRecord, value: float | None, now: datetime, reason: str = ""
    ) -> None:
        """Resolve ``rec`` and post it, but never a resolve before its open was delivered: an
        undelivered open goes first (and while it fails, both wait for the next cycle)."""
        patch: dict[str, Any] = {"value": value, **({"reason": reason} if reason else {})}
        self._store.resolve(rule, rec.key, now, patch)
        resolved = AlertRecord(
            rec.rule, rec.key, "resolved", rec.first_seen, now, now, {**rec.details, **patch}
        )
        if not rec.details.get("open_posted", False) and not self._deliver(resolved, "open"):
            return
        self._deliver(resolved, "resolve")

    def _retry_undelivered(self) -> None:
        for rec in self._store.undelivered():
            if not rec.details.get("open_posted", False) and not self._deliver(rec, "open"):
                continue
            if rec.state == "resolved" and not rec.details.get("resolve_posted", False):
                self._deliver(rec, "resolve")

    def _deliver(self, rec: AlertRecord, what: Literal["open", "resolve"]) -> bool:
        url = rec.details.get("webhook")
        if url:
            payload = AlertPayload(
                rule=rec.rule,
                key=rec.key,
                state="open" if what == "open" else "resolved",
                severity=rec.details.get("severity", "warning"),
                first_seen=rec.first_seen,
                last_seen=rec.last_seen,
                details={
                    "value": rec.details.get("value"),
                    **({"reason": rec.details["reason"]} if rec.details.get("reason") else {}),
                    **rec.details.get("context", {}),
                },
            )
            try:
                self._notifier.send(url, payload)
            except NotifyError:
                log.exception(
                    "alert %s/%s (%s) not delivered; retrying next cycle", rec.rule, rec.key, what
                )
                return False
        else:
            log.warning("alert %s/%s has no webhook configured", rec.rule, rec.key)
        self._store.mark_posted(rec, what)
        return True
