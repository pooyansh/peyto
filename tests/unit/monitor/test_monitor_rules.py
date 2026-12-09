"""monitoring.yaml loading and RuleEngine behaviour (fake clock, fake notifier, in-memory state)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import pytest

from peyto.config.secrets import apply_secrets
from peyto.monitor import InMemorySink
from peyto.monitor.alerts import AlertPayload, InMemoryAlertStore, NotifyError
from peyto.monitor.checks.base import Observation
from peyto.monitor.rules import (
    AlertRule,
    ConfigError,
    MonitoringConfig,
    RuleEngine,
    load_monitoring_config,
)

T0 = datetime(2026, 12, 8, 12, tzinfo=UTC)
YAML = """\
webhook: ${HOOK}
webhooks: { pager: "${PAGER:-https://pager.test/x}" }
rules:
  - { name: failed, check: job_failed, op: ">", threshold: 0, severity: critical }
  - { name: stale, check: heartbeat_age_s, threshold: 180, for: 2, webhook: pager }
  - { name: late, check: deadline_missed }
"""


class FakeClock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kw: float) -> None:
        self.now += timedelta(**kw)


class FakeNotifier:
    def __init__(self) -> None:
        self.sent: list[tuple[str, AlertPayload]] = []
        self.fail = False
        self.fail_states: set[str] = set()  # fail only the posts of these states

    def send(self, url: str, payload: AlertPayload) -> None:
        if self.fail or payload.state in self.fail_states:
            raise NotifyError("down")
        self.sent.append((url, payload))

    @property
    def states(self) -> list[str]:
        return [p.state for _, p in self.sent]


def _obs(check: str, key: str, value: float, breached: bool | None = None) -> Observation:
    return Observation(check, key, value, value > 0 if breached is None else breached, {"n": 1})


class Parts(NamedTuple):
    engine: RuleEngine
    clock: FakeClock
    notifier: FakeNotifier
    store: InMemoryAlertStore
    sink: InMemorySink


@pytest.fixture
def parts() -> Parts:
    clock, notifier, store, sink = FakeClock(), FakeNotifier(), InMemoryAlertStore(), InMemorySink()
    config = load_monitoring_config(YAML, {"HOOK": "https://hook.test/a"})
    return Parts(RuleEngine(config, store, notifier, sink, clock), clock, notifier, store, sink)


def test_the_shipped_webhook_variable_can_come_from_a_secret_file(tmp_path: Path) -> None:
    hook = tmp_path / "alert_webhook"
    hook.write_text("https://hooks.test/secret\n")
    shipped = (Path(__file__).parents[3] / "deploy" / "monitoring.yaml").read_text()
    env = apply_secrets({"PEYTO_ALERT_WEBHOOK_FILE": str(hook)})
    assert load_monitoring_config(shipped, env).webhook == "https://hooks.test/secret"


def test_config_expands_env_and_defaults() -> None:
    config = load_monitoring_config(YAML, {"HOOK": "https://hook.test/a"})
    assert config.webhook == "https://hook.test/a"
    assert config.webhooks == {"pager": "https://pager.test/x"}
    stale = config.rules[1]
    assert (stale.for_, stale.threshold, stale.op, stale.webhook) == (2, 180.0, None, "pager")
    assert config.url_for(stale) == "https://pager.test/x"
    assert config.url_for(config.rules[0]) == "https://hook.test/a"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("webhook: ${NOPE}", "NOPE"),
        ("rules: [{name: a}]", "check"),
        ("rules: [{name: a, check: c, op: '>'}]", "requires 'threshold'"),
        ("rules: [{name: a, check: c, op: '~', threshold: 1}]", "op"),
        ("rules: [{name: a, check: c, for: 0}]", "for"),
        ("rules: [{name: a, check: c}, {name: a, check: d}]", "unique"),
        ("rules: [{name: a, check: c, webhook: missing}]", "undefined webhooks"),
        ("rules: [{name: a, check: c, colour: red}]", "colour"),
        ("- just a list", "mapping"),
        ("rules: [", "invalid YAML"),
    ],
)
def test_config_validation_errors(text: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_monitoring_config(text, {})


def test_breach_posts_once_then_one_resolve(parts: Parts) -> None:
    engine, clock, notifier, store, _ = parts
    for _ in range(3):
        engine.evaluate([_obs("job_failed", "s/predict", 2)])
        clock.advance(minutes=5)
    assert notifier.states == ["open"]
    assert len(store.rows) == 1
    assert store.rows[0].first_seen == T0
    assert store.rows[0].last_seen == T0 + timedelta(minutes=10)
    url, payload = notifier.sent[0]
    assert url == "https://hook.test/a"
    assert (payload.rule, payload.key, payload.severity) == ("failed", "s/predict", "critical")
    engine.evaluate([_obs("job_failed", "s/predict", 0)])
    engine.evaluate([_obs("job_failed", "s/predict", 0)])
    assert notifier.states == ["open", "resolved"]
    assert store.rows[0].state == "resolved"
    assert store.rows[0].resolved_at == clock.now


def test_new_breach_after_recovery_opens_a_second_alert(parts: Parts) -> None:
    engine, clock, notifier, store, _ = parts
    for value in (1, 0, 1):
        engine.evaluate([_obs("job_failed", "k", value)])
        clock.advance(minutes=5)
    assert notifier.states == ["open", "resolved", "open"]
    assert [r.state for r in store.rows] == ["resolved", "open"]


def test_key_absent_from_a_check_that_ran_resolves(parts: Parts) -> None:
    engine, _, notifier, _, _ = parts
    engine.evaluate([_obs("job_failed", "k", 1)])
    engine.evaluate([], {"job_failed"})
    assert notifier.states == ["open", "resolved"]
    # A check that did not run leaves alerts alone.
    engine.evaluate([_obs("job_failed", "k", 1)])
    engine.evaluate([], set())
    assert notifier.states == ["open", "resolved", "open"]


def test_for_requires_consecutive_breaches(parts: Parts) -> None:
    engine, _, notifier, _, _ = parts
    hot, cool = _obs("heartbeat_age_s", "running", 300), _obs("heartbeat_age_s", "running", 10)
    engine.evaluate([hot])
    engine.evaluate([cool])  # streak reset
    engine.evaluate([hot])
    assert notifier.sent == []
    engine.evaluate([hot])
    assert notifier.states == ["open"]
    assert notifier.sent[0][0] == "https://pager.test/x"


def test_rule_without_threshold_uses_check_flag(parts: Parts) -> None:
    engine, _, notifier, _, _ = parts
    engine.evaluate([_obs("deadline_missed", "s/o", 60, breached=True)])
    assert notifier.states == ["open"]


def test_restart_does_not_repost_or_forget(parts: Parts) -> None:
    engine, clock, notifier, store, _ = parts
    engine.evaluate([_obs("job_failed", "k", 1)])
    config = load_monitoring_config(YAML, {"HOOK": "https://hook.test/a"})
    restarted = RuleEngine(config, store, notifier, None, clock)
    restarted.evaluate([_obs("job_failed", "k", 1)])
    assert notifier.states == ["open"]
    restarted.evaluate([_obs("job_failed", "k", 0)])
    assert notifier.states == ["open", "resolved"]


def test_failed_webhook_keeps_alert_open_and_retries_next_cycle(parts: Parts) -> None:
    engine, _, notifier, store, _ = parts
    notifier.fail = True
    engine.evaluate([_obs("job_failed", "k", 1)])
    assert store.rows[0].state == "open"
    assert notifier.sent == []
    notifier.fail = False
    engine.evaluate([_obs("job_failed", "k", 1)])
    assert notifier.states == ["open"]
    engine.evaluate([_obs("job_failed", "k", 1)])
    assert notifier.states == ["open"]


def test_failed_resolve_post_is_retried(parts: Parts) -> None:
    engine, _, notifier, store, _ = parts
    engine.evaluate([_obs("job_failed", "k", 1)])
    notifier.fail = True
    engine.evaluate([_obs("job_failed", "k", 0)])
    assert store.rows[0].state == "resolved"
    notifier.fail = False
    engine.evaluate([_obs("job_failed", "k", 0)])
    engine.evaluate([_obs("job_failed", "k", 0)])
    assert notifier.states == ["open", "resolved"]


def test_observations_are_written_to_data_checks(parts: Parts) -> None:
    engine, _, _, _, sink = parts
    engine.evaluate([Observation("job_failed", "s/predict", 2.0, True, {"n": 1}, spec="s")])
    assert sink.data_checks == [
        {
            "spec": "s",
            "check": "job_failed",
            "key": "s/predict",
            "value": 2.0,
            "as_of": T0,
            "details": {"n": 1},
        }
    ]


def test_no_webhook_configured_still_tracks_state() -> None:
    notifier, store = FakeNotifier(), InMemoryAlertStore()
    engine = RuleEngine(
        MonitoringConfig.model_validate({"rules": [{"name": "r", "check": "c"}]}),
        store,
        notifier,
        None,
        FakeClock(),
    )
    engine.evaluate([_obs("c", "k", 1)])
    assert notifier.sent == []
    assert store.rows[0].state == "open"


def test_threshold_rule_falls_back_to_check_flag_when_value_is_missing() -> None:
    rule = AlertRule(name="fresh", check="online_freshness", threshold=60)
    never = Observation("online_freshness", "s", None, True, {"never": True}, spec="s")
    fresh = Observation("online_freshness", "s", None, False, {}, spec="s")
    assert rule.breached(never)
    assert not rule.breached(fresh)


def test_resolve_is_never_posted_before_open_was_delivered(parts: Parts) -> None:
    engine, _, notifier, store, _ = parts
    notifier.fail_states = {"open"}  # a flaky webhook: only the open post fails
    engine.evaluate([_obs("job_failed", "k", 1)])
    engine.evaluate([_obs("job_failed", "k", 0)])  # recovered; a resolve post would succeed
    assert notifier.sent == []
    assert store.rows[0].state == "resolved"

    notifier.fail_states = set()
    engine.evaluate([_obs("job_failed", "k", 0)])
    assert notifier.states == ["open", "resolved"]  # in order, each once
    engine.evaluate([_obs("job_failed", "k", 0)])
    assert notifier.states == ["open", "resolved"]


def _engine_without(rule: str, parts: Parts) -> RuleEngine:
    config = load_monitoring_config(YAML, {"HOOK": "https://hook.test/a"})
    kept = [r for r in config.rules if r.name != rule]
    smaller = MonitoringConfig(webhook=config.webhook, webhooks=config.webhooks, rules=kept)
    return RuleEngine(smaller, parts.store, parts.notifier, None, parts.clock)


def test_open_alerts_of_a_rule_that_is_no_longer_configured_resolve_once(parts: Parts) -> None:
    parts.engine.evaluate([_obs("job_failed", "k", 1)])
    edited = _engine_without("failed", parts)
    edited.evaluate([], set())
    edited.evaluate([], set())
    assert parts.notifier.states == ["open", "resolved"]
    assert parts.notifier.sent[1][1].details["reason"] == "rule removed"
    assert parts.store.rows[0].state == "resolved"


def test_alerts_of_a_check_that_is_not_registered_at_all_resolve(parts: Parts) -> None:
    engine, _, notifier, store, _ = parts
    engine.evaluate([_obs("job_failed", "k", 1)])
    # The check raised this cycle: its alerts stay.
    engine.evaluate([], set(), registered={"job_failed"})
    assert notifier.states == ["open"]
    # job_failed is not among the checks the monitor runs any more (e.g. a skew check that needs
    # a feature source that is no longer configured).
    engine.evaluate([], set(), registered={"heartbeat_age_s"})
    engine.evaluate([], set(), registered={"heartbeat_age_s"})
    assert notifier.states == ["open", "resolved"]
    assert notifier.sent[1][1].details["reason"] == "check not running"
    assert store.rows[0].state == "resolved"


def test_for_streak_survives_a_restart(parts: Parts) -> None:
    engine, clock, notifier, store, _ = parts
    hot = _obs("heartbeat_age_s", "running", 300)
    engine.evaluate([hot])  # 1 of 2 breaching cycles
    config = load_monitoring_config(YAML, {"HOOK": "https://hook.test/a"})
    restarted = RuleEngine(config, store, notifier, None, clock)
    restarted.evaluate([hot])
    assert notifier.states == ["open"]

    # A recovery clears the persisted count, so the next breach starts again from one.
    restarted.evaluate([_obs("heartbeat_age_s", "running", 10)])
    again = RuleEngine(config, store, notifier, None, clock)
    again.evaluate([hot])
    assert notifier.states == ["open", "resolved"]
    again.evaluate([hot])
    assert notifier.states == ["open", "resolved", "open"]
