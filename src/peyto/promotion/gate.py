"""The promotion gate: pure evaluation of evidence against the spec's gate config."""

from dataclasses import dataclass
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "BacktestEvidence",
    "ChampionEvidence",
    "Check",
    "CheckStatus",
    "Evidence",
    "GateConfig",
    "GateResult",
    "LoadableEvidence",
    "evaluate",
]

CheckStatus = Literal["passed", "failed", "not_applicable", "pending"]
NO_BACKTEST = "no valid backtest"
BACKTEST_SUCCEEDED = "SUCCEEDED"


class GateConfig(BaseModel):
    """The spec's ``promotion.gate`` block.

    Attributes:
        metric: Gate metric; only skill versus the seasonal naive benchmark.
        min: Minimum skill versus the benchmark.
        epsilon: Relative tolerance versus the champion.
        coverage_band: Inclusive band for 80% interval coverage, or None to skip.
        approval: Whether an approver must call promote.
        distinct_approver: Whether the approver must differ from the run's author.
    """

    model_config = ConfigDict(extra="forbid")

    metric: Literal["skill_vs_snaive"] = "skill_vs_snaive"
    min: float
    epsilon: float = Field(default=0.01, ge=0)
    coverage_band: tuple[float, float] | None = (0.72, 0.88)
    approval: Literal["required", "none"] = "required"
    distinct_approver: bool = False

    @model_validator(mode="after")
    def _check_band(self) -> Self:
        if self.coverage_band is not None:
            lo, hi = self.coverage_band
            if not 0 <= lo < hi <= 1:
                raise ValueError(f"coverage_band must satisfy 0 <= lo < hi <= 1, got {lo}, {hi}")
        return self


@dataclass(frozen=True)
class BacktestEvidence:
    """Result of the candidate's linked backtest run."""

    state: str
    spec_version: int
    config_hash: str
    skill: float
    wape: float
    event_window_error: float | None
    coverage80: float | None


@dataclass(frozen=True)
class ChampionEvidence:
    """The current champion re-scored on the challenger's origins."""

    version: int
    wape: float
    event_window_error: float | None


@dataclass(frozen=True)
class LoadableEvidence:
    """Whether the model can be loaded in the inference image."""

    conformance_passed: bool
    plugin_installed: bool
    missing_manifest_keys: tuple[str, ...]


@dataclass(frozen=True)
class Evidence:
    """Everything the gate needs to decide on a candidate."""

    candidate_version: int
    expected_spec_version: int
    expected_config_hash: str
    backtest: BacktestEvidence | None
    champion: ChampionEvidence | None
    loadable: LoadableEvidence
    author: str
    has_events: bool
    has_quantiles: bool


@dataclass(frozen=True)
class Check:
    """Outcome of a single gate check."""

    name: str
    status: CheckStatus
    reason: str


@dataclass(frozen=True)
class GateResult:
    """Outcome of all gate checks, bound to the candidate and approver it was evaluated for.

    Attributes:
        checks: One check per gate row.
        candidate_version: The model version the evidence described.
        approver: The approver the approval check was evaluated with, or None (dry run).
    """

    checks: tuple[Check, ...]
    candidate_version: int
    approver: str | None = None

    @property
    def passed(self) -> bool:
        """True when no check failed and none is pending."""
        return all(c.status in ("passed", "not_applicable") for c in self.checks)

    @property
    def ready_for_approval(self) -> bool:
        """True when no check failed (pending approval is allowed)."""
        return all(c.status != "failed" for c in self.checks)

    @property
    def reasons(self) -> tuple[str, ...]:
        """Reasons of the failed checks."""
        return tuple(c.reason for c in self.checks if c.status == "failed")

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form for the audit column."""
        return {
            "candidate_version": self.candidate_version,
            "approver": self.approver,
            "passed": self.passed,
            "ready_for_approval": self.ready_for_approval,
            "reasons": list(self.reasons),
            "checks": [
                {"name": c.name, "status": c.status, "reason": c.reason} for c in self.checks
            ],
        }


def _check(name: str, ok: bool, reason: str) -> Check:
    return Check(name, "passed" if ok else "failed", "" if ok else reason)


def _na(name: str, reason: str) -> Check:
    return Check(name, "not_applicable", reason)


def _valid_backtest(evidence: Evidence) -> BacktestEvidence | None:
    bt = evidence.backtest
    if (
        bt is None
        or bt.state != BACKTEST_SUCCEEDED
        or bt.spec_version != evidence.expected_spec_version
        or bt.config_hash != evidence.expected_config_hash
    ):
        return None
    return bt


def _backtest_exists(evidence: Evidence, bt: BacktestEvidence | None) -> Check:
    name = "backtest_exists"
    if bt is not None:
        return Check(name, "passed", "")
    got = evidence.backtest
    if got is None:
        return Check(name, "failed", "no backtest linked to this version")
    if got.state != BACKTEST_SUCCEEDED:
        return Check(name, "failed", f"backtest state is {got.state}, expected SUCCEEDED")
    return Check(name, "failed", "backtest spec version or config does not match")


def _beats_benchmark(config: GateConfig, bt: BacktestEvidence | None) -> Check:
    name = "beats_benchmark"
    if bt is None:
        return Check(name, "failed", NO_BACKTEST)
    return _check(
        name,
        bt.skill >= config.min,
        f"skill vs seasonal naive {bt.skill} is below the minimum {config.min}",
    )


def _not_worse(config: GateConfig, ev: Evidence, bt: BacktestEvidence | None) -> Check:
    name = "not_worse_than_champion"
    if ev.champion is None:
        return _na(name, "first promotion, no champion")
    if bt is None:
        return Check(name, "failed", NO_BACKTEST)
    limit = ev.champion.wape * (1 + config.epsilon)
    return _check(
        name,
        bt.wape <= limit,
        f"WAPE {bt.wape} exceeds champion WAPE {ev.champion.wape} within epsilon "
        f"{config.epsilon} (limit {limit})",
    )


def _event_windows(config: GateConfig, ev: Evidence, bt: BacktestEvidence | None) -> Check:
    name = "event_windows"
    if ev.champion is None:
        return _na(name, "first promotion, no champion")
    if not ev.has_events:
        return _na(name, "spec declares no events")
    if bt is None:
        return Check(name, "failed", NO_BACKTEST)
    mine, theirs = bt.event_window_error, ev.champion.event_window_error
    if mine is None or theirs is None:
        return Check(name, "failed", "event-window error missing for candidate or champion")
    return _check(
        name,
        mine <= theirs * (1 + config.epsilon),
        f"event-window error {mine} is worse than champion {theirs} beyond epsilon "
        f"{config.epsilon}",
    )


def _calibrated(config: GateConfig, ev: Evidence, bt: BacktestEvidence | None) -> Check:
    name = "calibrated"
    if not ev.has_quantiles or config.coverage_band is None:
        return _na(name, "no quantiles or no coverage band")
    if bt is None:
        return Check(name, "failed", NO_BACKTEST)
    if bt.coverage80 is None:
        return Check(name, "failed", "80% interval coverage missing")
    lo, hi = config.coverage_band
    return _check(
        name,
        lo <= bt.coverage80 <= hi,
        f"80% interval coverage {bt.coverage80} outside band [{lo}, {hi}]",
    )


def _loadable(ev: Evidence) -> Check:
    name = "loadable_here"
    ld = ev.loadable
    problems: list[str] = []
    if not ld.conformance_passed:
        problems.append("plugin conformance did not pass")
    if not ld.plugin_installed:
        problems.append("plugin version not installed in the inference image")
    if ld.missing_manifest_keys:
        problems.append(f"manifest missing keys: {', '.join(ld.missing_manifest_keys)}")
    return _check(name, not problems, "; ".join(problems))


def _approved(config: GateConfig, ev: Evidence, approver: str | None) -> Check:
    name = "approved"
    if config.approval == "none":
        return Check(name, "passed", "approval not required")
    if approver is None:
        return Check(name, "pending", "awaiting approver")
    if config.distinct_approver and approver == ev.author:
        return Check(name, "failed", "approver must differ from the run's author")
    return Check(name, "passed", "")


def evaluate(config: GateConfig, evidence: Evidence, *, approver: str | None) -> GateResult:
    """Evaluate the seven gate checks in order.

    Args:
        config: The spec's gate configuration.
        evidence: Collected evidence for the candidate.
        approver: The approving user, or None for a dry run.

    Returns:
        The result with one check per gate row.
    """
    bt = _valid_backtest(evidence)
    return GateResult(
        checks=(
            _backtest_exists(evidence, bt),
            _beats_benchmark(config, bt),
            _not_worse(config, evidence, bt),
            _event_windows(config, evidence, bt),
            _calibrated(config, evidence, bt),
            _loadable(evidence),
            _approved(config, evidence, approver),
        ),
        candidate_version=evidence.candidate_version,
        approver=approver,
    )
