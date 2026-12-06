"""Unit tests for the pure promotion gate."""

import json
from dataclasses import replace

import pytest
from pydantic import ValidationError

from peyto.promotion.gate import (
    BacktestEvidence,
    ChampionEvidence,
    Evidence,
    GateConfig,
    GateResult,
    LoadableEvidence,
    evaluate,
)

CHECK_NAMES = (
    "backtest_exists",
    "beats_benchmark",
    "not_worse_than_champion",
    "event_windows",
    "calibrated",
    "loadable_here",
    "approved",
)


def make_config(**kw: object) -> GateConfig:
    return GateConfig(**{"min": 0.05, **kw})  # type: ignore[arg-type]


def make_evidence(**kw: object) -> Evidence:
    base = Evidence(
        candidate_version=3,
        expected_spec_version=2,
        expected_config_hash="abc",
        backtest=BacktestEvidence(
            state="SUCCEEDED",
            spec_version=2,
            config_hash="abc",
            skill=0.10,
            wape=0.20,
            event_window_error=0.30,
            coverage80=0.80,
        ),
        champion=ChampionEvidence(version=2, wape=0.21, event_window_error=0.31),
        loadable=LoadableEvidence(True, True, ()),
        author="alice",
        has_events=True,
        has_quantiles=True,
    )
    return replace(base, **kw)  # type: ignore[arg-type]


def with_bt(**kw: object) -> Evidence:
    ev = make_evidence()
    assert ev.backtest is not None
    return replace(ev, backtest=replace(ev.backtest, **kw))  # type: ignore[arg-type]


def status(result: GateResult, name: str) -> str:
    return next(c.status for c in result.checks if c.name == name)


def run(ev: Evidence, cfg: GateConfig | None = None, approver: str | None = "bob") -> GateResult:
    return evaluate(cfg or make_config(), ev, approver=approver)


def test_all_good_passes_with_seven_checks_in_order() -> None:
    res = run(make_evidence())
    assert tuple(c.name for c in res.checks) == CHECK_NAMES
    assert res.passed
    assert res.reasons == ()
    assert all(c.status == "passed" for c in res.checks)


@pytest.mark.parametrize(
    "ev",
    [
        make_evidence(backtest=None),
        with_bt(state="FAILED"),
        with_bt(spec_version=1),
        with_bt(config_hash="zzz"),
    ],
)
def test_invalid_backtest_fails_dependent_checks(ev: Evidence) -> None:
    res = run(ev)
    for name in ("backtest_exists", "beats_benchmark", "not_worse_than_champion"):
        assert status(res, name) == "failed"
    assert status(res, "event_windows") == "failed"
    assert status(res, "calibrated") == "failed"
    assert "no valid backtest" in res.reasons
    assert not res.passed


def test_invalid_backtest_first_promotion_champion_checks_not_applicable() -> None:
    res = run(make_evidence(backtest=None, champion=None, has_events=False, has_quantiles=False))
    assert status(res, "beats_benchmark") == "failed"
    assert status(res, "not_worse_than_champion") == "not_applicable"
    assert status(res, "event_windows") == "not_applicable"
    assert status(res, "calibrated") == "not_applicable"


def test_beats_benchmark_boundary() -> None:
    assert status(run(with_bt(skill=0.05)), "beats_benchmark") == "passed"
    assert status(run(with_bt(skill=0.0499)), "beats_benchmark") == "failed"


def test_first_promotion_skips_champion_checks() -> None:
    res = run(make_evidence(champion=None))
    assert status(res, "not_worse_than_champion") == "not_applicable"
    assert status(res, "event_windows") == "not_applicable"
    assert res.passed


def test_wape_epsilon_boundary() -> None:
    champ = ChampionEvidence(version=2, wape=0.5, event_window_error=0.3)
    limit = 0.5 * (1 + 0.01)
    ok = replace(with_bt(wape=limit), champion=champ)
    assert status(run(ok), "not_worse_than_champion") == "passed"
    above = replace(with_bt(wape=limit + 1e-9), champion=champ)
    assert status(run(above), "not_worse_than_champion") == "failed"


def test_wape_custom_epsilon() -> None:
    champ = ChampionEvidence(version=2, wape=0.5, event_window_error=0.3)
    ev = replace(with_bt(wape=0.52), champion=champ)
    assert status(run(ev), "not_worse_than_champion") == "failed"
    assert status(run(ev, make_config(epsilon=0.05)), "not_worse_than_champion") == "passed"


def test_event_window_boundary_and_failure() -> None:
    champ = ChampionEvidence(version=2, wape=0.5, event_window_error=0.4)
    ok = replace(with_bt(event_window_error=0.4 * 1.01), champion=champ)
    bad = replace(with_bt(event_window_error=0.4 * 1.01 + 1e-9), champion=champ)
    assert status(run(ok), "event_windows") == "passed"
    assert status(run(bad), "event_windows") == "failed"


def test_event_windows_not_applicable_without_events() -> None:
    res = run(make_evidence(has_events=False))
    assert status(res, "event_windows") == "not_applicable"


def test_event_windows_fail_when_error_missing() -> None:
    assert status(run(with_bt(event_window_error=None)), "event_windows") == "failed"
    ev = replace(make_evidence(), champion=ChampionEvidence(2, 0.2, None))
    assert status(run(ev), "event_windows") == "failed"


@pytest.mark.parametrize(
    ("cov", "expected"),
    [(0.72, "passed"), (0.88, "passed"), (0.80, "passed"), (0.7199, "failed"), (0.8801, "failed")],
)
def test_coverage_band_inclusive(cov: float, expected: str) -> None:
    assert status(run(with_bt(coverage80=cov)), "calibrated") == expected


def test_calibrated_missing_coverage_fails() -> None:
    assert status(run(with_bt(coverage80=None)), "calibrated") == "failed"


def test_calibrated_not_applicable_cases() -> None:
    assert status(run(make_evidence(has_quantiles=False)), "calibrated") == "not_applicable"
    res = run(with_bt(coverage80=0.1), make_config(coverage_band=None))
    assert status(res, "calibrated") == "not_applicable"


@pytest.mark.parametrize(
    "loadable",
    [
        LoadableEvidence(False, True, ()),
        LoadableEvidence(True, False, ()),
        LoadableEvidence(True, True, ("feast_sha",)),
    ],
)
def test_loadable_failures(loadable: LoadableEvidence) -> None:
    res = run(make_evidence(loadable=loadable))
    assert status(res, "loadable_here") == "failed"
    assert not res.passed


def test_missing_manifest_keys_named_in_reason() -> None:
    res = run(make_evidence(loadable=LoadableEvidence(True, True, ("feast_sha", "image"))))
    assert any("feast_sha" in r and "image" in r for r in res.reasons)


def test_dry_run_is_pending_and_ready_for_approval() -> None:
    res = run(make_evidence(), approver=None)
    assert status(res, "approved") == "pending"
    assert not res.passed
    assert res.ready_for_approval
    assert res.reasons == ()


def test_dry_run_with_failure_not_ready() -> None:
    res = run(with_bt(skill=0.0), approver=None)
    assert not res.ready_for_approval
    assert len(res.reasons) == 1


def test_approval_none_passes_without_approver() -> None:
    res = run(make_evidence(), make_config(approval="none"), approver=None)
    assert status(res, "approved") == "passed"
    assert res.passed


def test_distinct_approver() -> None:
    cfg = make_config(distinct_approver=True)
    assert status(run(make_evidence(), cfg, approver="alice"), "approved") == "failed"
    assert status(run(make_evidence(), cfg, approver="bob"), "approved") == "passed"
    assert status(run(make_evidence(), make_config(), approver="alice"), "approved") == "passed"


def test_to_dict_round_trips_through_json() -> None:
    res = run(with_bt(skill=0.0), approver=None)
    data = json.loads(json.dumps(res.to_dict()))
    assert data["passed"] is False
    assert data["ready_for_approval"] is False
    assert [c["name"] for c in data["checks"]] == list(CHECK_NAMES)
    assert data["reasons"] == list(res.reasons)
    assert set(data["checks"][0]) == {"name", "status", "reason"}


def test_gate_config_parses_spec_example() -> None:
    cfg = GateConfig.model_validate(
        {"metric": "skill_vs_snaive", "min": 0.05, "approval": "required"}
    )
    assert cfg.min == 0.05
    assert cfg.epsilon == 0.01
    assert cfg.coverage_band == (0.72, 0.88)
    assert cfg.distinct_approver is False


@pytest.mark.parametrize("band", [(0.9, 0.8), (0.8, 0.8), (-0.1, 0.5), (0.5, 1.1)])
def test_gate_config_rejects_bad_band(band: tuple[float, float]) -> None:
    with pytest.raises(ValidationError):
        GateConfig(min=0.05, coverage_band=band)


def test_gate_config_rejects_negative_epsilon_and_extra_keys() -> None:
    with pytest.raises(ValidationError):
        GateConfig(min=0.05, epsilon=-0.1)
    with pytest.raises(ValidationError):
        GateConfig.model_validate({"min": 0.05, "bogus": 1})


def test_result_is_bound_to_candidate_and_approver() -> None:
    res = run(make_evidence(), approver="bob")
    assert (res.candidate_version, res.approver) == (3, "bob")
    d = res.to_dict()
    assert d["candidate_version"] == 3 and d["approver"] == "bob"
    assert run(make_evidence(), approver=None).approver is None
