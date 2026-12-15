"""The showcase driver: its step plan, resume behaviour and gate verdict recording."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import yaml

from showcase.results import Results, load_results
from showcase.run import Session, backfill_origins, engine_spec, run_m5
from tests.unit.showcase.fakes import GATE_REFUSAL, FakeApi, FakeOps

SPEC = Path(__file__).parents[3] / "showcase" / "specs" / "m5_ca1_units.yaml"
KEYS = {role: f"pk_{role}" for role in ("admin", "modeler", "approver", "viewer")}


def _session(tmp_path: Path, api: FakeApi, ops: FakeOps) -> Session:
    base = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    path = tmp_path / "results.json"
    return Session(
        api=api,
        ops=ops,
        keys=KEYS,
        results=load_results(path, dataset="m5", spec=base["metadata"]["name"]),
        results_path=path,
        spec_name=base["metadata"]["name"],
        base_spec=base,
        observations=tmp_path / "m5.parquet",
    )


def test_backfill_origins_are_weekly_period_starts_whose_28_days_are_all_known() -> None:
    origins = backfill_origins()
    assert origins == [
        datetime(2016, 4, 3, 7, tzinfo=UTC),
        datetime(2016, 4, 10, 7, tzinfo=UTC),
        datetime(2016, 4, 17, 7, tzinfo=UTC),
        datetime(2016, 4, 24, 7, tzinfo=UTC),
    ]


def test_engine_spec_swaps_only_the_model_block() -> None:
    base = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    doc = engine_spec(base, "catboost")
    assert doc["model"]["plugin"] == "mlf_gbm"
    assert doc["model"]["params"] == {"engine": "catboost", "clip_min": 0.0}
    assert doc["model"]["compute"] == "big"
    assert doc["model"]["quantiles"] == base["model"]["quantiles"]
    assert {k: v for k, v in doc.items() if k != "model"} == {
        k: v for k, v in base.items() if k != "model"
    }
    assert base["model"]["plugin"] == "seasonal_naive"  # the input is untouched


def test_full_run_registers_one_spec_version_per_model_and_records_verdicts(
    tmp_path: Path,
) -> None:
    api, ops = FakeApi(refuse=frozenset({"mlf_gbm:catboost"})), FakeOps()
    results = run_m5(_session(tmp_path, api, ops), ["lightgbm", "catboost"])

    assert [m.label for m in results.models] == [
        "seasonal_naive",
        "mlf_gbm/lightgbm",
        "mlf_gbm/catboost",
    ]
    assert [m.verdict for m in results.models] == ["promoted", "promoted", "refused"]
    assert results.models[2].reasons == [GATE_REFUSAL]
    assert [s["model"]["plugin"] for s in api.specs] == ["seasonal_naive", "mlf_gbm", "mlf_gbm"]
    assert len(ops.loaded) == 1 and ops.built == 1
    assert results.models[0].metrics["wape"] == 0.8
    assert [r.h for r in results.models[0].by_h] == [1, 2]


def test_backfill_uses_the_last_promoted_model_at_four_origins(tmp_path: Path) -> None:
    api = FakeApi(refuse=frozenset({"mlf_gbm:catboost"}))
    results = run_m5(_session(tmp_path, api, FakeOps()), ["lightgbm", "catboost"])

    predicts = [
        b for _, p, kw in api.calls if p == "/v1/runs" and (b := kw["json"])["kind"] == "predict"
    ]
    assert len(predicts) == 4 and {p["purpose"] for p in predicts} == {"official"}
    assert {p["version"] for p in predicts} == {results.models[1].spec_version}
    assert len(results.backfills) == 4 and results.backfills[0].model_version == 2


def test_backtest_and_train_use_the_registered_version_and_the_last_sales_day(
    tmp_path: Path,
) -> None:
    api = FakeApi()
    run_m5(_session(tmp_path, api, FakeOps()), ["lightgbm"])
    fits = [
        kw["json"] for _, p, kw in api.calls if p == "/v1/runs" and kw["json"]["kind"] != "predict"
    ]
    assert [(f["kind"], f["version"]) for f in fits] == [
        ("backtest", 1), ("train", 1), ("backtest", 2), ("train", 2)
    ]  # fmt: skip
    assert {f["origin"] for f in fits} == {"2016-05-22T07:00:00+00:00"}


def test_a_second_run_resumes_and_repeats_nothing(tmp_path: Path) -> None:
    api, ops = FakeApi(), FakeOps()
    run_m5(_session(tmp_path, api, ops), ["lightgbm"])
    calls = len(api.calls)

    again = run_m5(_session(tmp_path, api, ops), ["lightgbm"])

    assert len(ops.loaded) == 1 and ops.built == 1
    assert [c for c in api.calls[calls:] if c[0] != "GET"] == []
    assert isinstance(again, Results) and len(again.models) == 2


def test_an_interrupted_run_continues_from_the_recorded_job(tmp_path: Path) -> None:
    api, ops = FakeApi(), FakeOps()
    first = _session(tmp_path, api, ops)
    first.results.done["load"] = 1.0
    first.save()
    run_m5(_session(tmp_path, api, ops), [])
    assert ops.loaded == []  # the load step was recorded as done


def test_a_failed_recorded_job_is_resubmitted_on_resume(tmp_path: Path) -> None:
    api, ops = FakeApi(), FakeOps()
    first = _session(tmp_path, api, ops)
    run_m5(first, [])
    stale = first.results.models[0]
    failed = stale.backtest_job
    assert failed is not None
    stale.backtest_seconds = None  # as if the run stopped while waiting for this job
    del first.results.done["benchmark"]
    first.save()
    api.job_state[failed] = "FAILED"

    resumed = _session(tmp_path, api, ops)
    run_m5(resumed, [])

    assert resumed.results.models[0].backtest_job not in (None, failed)
    assert resumed.results.models[0].backtest_seconds is not None


def test_backtest_run_id_comes_from_the_job_view(tmp_path: Path) -> None:
    api = FakeApi()
    results = run_m5(_session(tmp_path, api, FakeOps()), [])

    job = results.models[0].backtest_job
    assert job is not None
    assert results.models[0].backtest_run == f"run-{job[-4:]}"
    assert ("GET", f"/v1/jobs/{job}", {}) in api.calls
    assert not any("core.runs" in str(call) for call in api.calls)
