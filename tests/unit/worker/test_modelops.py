"""``modelops``: model runs through the executor, in-process and through the run directory."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pyarrow as pa
import pytest

from peyto.executor.port import (
    DEFAULT_PROFILE,
    ImageRef,
    ImageUnavailable,
    PreparedRun,
    ResourceProfile,
    RunHandle,
)
from peyto.executor.subprocess import SubprocessExecutor
from peyto.jobqueue.client import Job, Lease, LeaseLost
from peyto.plugins.ar_recursive import ARRecursive
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.registry.port import FetchedArtifact, artifact_id_for
from peyto.runner import ops
from peyto.runner.contract import Fold
from peyto.testing import make_inputs
from peyto.worker import modelops
from peyto.worker.bootstrap import ConfigError, build_context
from peyto.worker.context import WorkerContext
from peyto.worker.modelops import ModelRef

QUANTILES = (0.1, 0.5, 0.9)
JOB = UUID("00000000-0000-0000-0000-0000000000aa")


def _lease(attempt: int = 1, job_id: UUID = JOB) -> Lease:
    job = Job(
        id=job_id,
        queue="experiment",
        kind="backtest",
        spec_name="s",
        origin=None,
        as_of=None,
        attempts=attempt,
        state="RUNNING",
        worker_id="w1",
        payload={},
        depends_on=(),
        purpose="official",
        model_version=None,
        pin_as_of=False,
        not_before=None,
        spec_version=None,
        submitted_by=None,
    )
    return Lease(job, "w1", attempt, datetime(2026, 12, 11, tzinfo=UTC))


class FakeQueue:
    """Stands in for ``QueueClient``: records every ``record_manifest``."""

    manifests: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, conn: Any) -> None:
        pass

    def record_manifest(self, lease: Lease, manifest: dict[str, Any], *, strict: bool) -> bool:
        assert strict
        type(self).manifests.append(json.loads(json.dumps(manifest)))
        return True


@pytest.fixture(autouse=True)
def _fresh_attempt() -> None:
    modelops._ATTEMPT.set(None)


@pytest.fixture(autouse=True)
def fake_queue(monkeypatch: pytest.MonkeyPatch) -> type[FakeQueue]:
    FakeQueue.manifests = []
    monkeypatch.setattr(modelops, "QueueClient", FakeQueue)
    return FakeQueue


def _ctx(tmp_path: Path, executor: Any = None) -> WorkerContext:
    kwargs: dict[str, Any] = {} if executor is None else {"executor": executor}
    return WorkerContext(
        connect=MagicMock(),
        features=MagicMock(),
        registry=MagicMock(),
        image_tag=None,
        workdir=tmp_path / "work",
        worker_id="w1",
        **kwargs,
    )


def _history() -> pa.Table:
    return make_inputs(n_series=2, n_periods=40).history


def _folds(history: pa.Table, n: int = 3) -> tuple[Fold, ...]:
    ds = sorted(set(history["ds"].to_pylist()))
    return tuple(Fold(o, (ds[ds.index(o) + 1],), (1,)) for o in ds[-n - 2 : -2])


SN = ModelRef("seasonal_naive", SeasonalNaive.version, {"season_length": 5}, cls=SeasonalNaive)


def test_inprocess_fit_matches_fit_model(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=2, n_periods=40)
    ref = ModelRef("ar_recursive", ARRecursive.version, {}, cls=ARRecursive)
    ctx = _ctx(tmp_path)
    result = modelops.fit(ctx, MagicMock(), _lease(), MagicMock(), ref, inputs, seed=3)
    direct = ops.fit_model(ARRecursive, {}, inputs, seed=3)
    direct_manifest = direct.save(str(tmp_path / "direct"))
    assert result.manifest == direct_manifest
    assert result.requirements is None and result.image is None
    restored = ARRecursive.load(str(result.artifact_dir), result.manifest)
    assert restored.predict(inputs, quantiles=QUANTILES).table.equals(
        direct.predict(inputs, quantiles=QUANTILES).table
    )
    assert result.artifact_dir.is_relative_to(tmp_path / "work" / str(JOB) / "1")


def test_inprocess_runs_record_no_executor_block(
    tmp_path: Path, fake_queue: type[FakeQueue]
) -> None:
    history = _history()
    ctx = _ctx(tmp_path)
    modelops.folds(
        ctx, MagicMock(), _lease(), MagicMock(), SN, history, _folds(history),
        seed=1, quantiles=QUANTILES, role="candidate",
    )  # fmt: skip
    assert fake_queue.manifests == []
    assert not (tmp_path / "work" / "runs").exists()


def test_inprocess_plugin_error_reaches_the_caller_unchanged(tmp_path: Path) -> None:
    bad = ModelRef(
        "seasonal_naive", SeasonalNaive.version, {"season_length": -1}, cls=SeasonalNaive
    )
    history = _history()
    with pytest.raises(ValueError, match="season_length"):
        modelops.folds(
            _ctx(tmp_path), MagicMock(), _lease(), MagicMock(), bad, history, _folds(history),
            seed=1, quantiles=QUANTILES, role="champion",
        )  # fmt: skip


def test_folds_check_is_the_keepers_check(tmp_path: Path) -> None:
    history = _history()
    keeper = MagicMock()
    modelops.folds(
        _ctx(tmp_path), MagicMock(), _lease(), keeper, SN, history, _folds(history, 3),
        seed=1, quantiles=QUANTILES, role="candidate",
    )  # fmt: skip
    assert keeper.check.call_count == 3


def _folds_run(
    ctx: WorkerContext, lease: Lease, role: str, history: pa.Table | None = None
) -> list[pa.Table]:
    history = history if history is not None else _history()
    return modelops.folds(
        ctx, MagicMock(), lease, MagicMock(), SN, history, _folds(history),
        seed=1, quantiles=QUANTILES, role=role,  # type: ignore[arg-type]
    )  # fmt: skip


def test_two_runs_one_attempt_block_keeps_both(tmp_path: Path, fake_queue: type[FakeQueue]) -> None:
    ctx = _ctx(tmp_path, SubprocessExecutor())
    lease = _lease()
    candidate = _folds_run(ctx, lease, "candidate")
    champion = _folds_run(ctx, lease, "champion")
    assert [t.equals(c) for t, c in zip(candidate, champion, strict=True)] == [True] * 3
    last = fake_queue.manifests[-1]["executor"]
    assert len(last["runs"]) == 2
    assert {run["role"] for run in last["runs"].values()} == {"candidate", "champion"}
    first = fake_queue.manifests[0]["executor"]
    assert len(first["runs"]) == 1  # the candidate's handle, written on its own first


def test_handle_recorded_right_after_start(tmp_path: Path) -> None:
    order: list[str] = []

    class Spy(SubprocessExecutor):
        def start(self, run: PreparedRun) -> RunHandle:
            order.append("start")
            return super().start(run)

        def status(self, handle: RunHandle) -> Any:
            order.append("status")
            return super().status(handle)

    class Queue(FakeQueue):
        def record_manifest(self, lease: Lease, manifest: dict[str, Any], *, strict: bool) -> bool:
            order.append("record")
            return super().record_manifest(lease, manifest, strict=strict)

    import peyto.worker.modelops as module

    original = module.QueueClient
    module.QueueClient = Queue  # type: ignore[misc]
    try:
        _folds_run(_ctx(tmp_path, Spy()), _lease(), "candidate")
    finally:
        module.QueueClient = original  # type: ignore[misc]
    assert order[:3] == ["start", "record", "status"]


def test_run_key_includes_role(tmp_path: Path, fake_queue: type[FakeQueue]) -> None:
    ctx = _ctx(tmp_path, SubprocessExecutor())
    _folds_run(ctx, _lease(), "candidate")
    _folds_run(ctx, _lease(), "champion")
    runs = fake_queue.manifests[-1]["executor"]["runs"]
    assert len(runs) == 2  # equal plugin, params, image and inputs, but two keys
    assert modelops.compute_run_key(JOB, "candidate", "fp") != modelops.compute_run_key(
        JOB, "champion", "fp"
    )


def test_run_key_ignores_attempt_and_launch(tmp_path: Path, fake_queue: type[FakeQueue]) -> None:
    ctx = _ctx(tmp_path, SubprocessExecutor())
    _folds_run(ctx, _lease(attempt=1), "candidate")
    _folds_run(ctx, _lease(attempt=2), "candidate")
    first, second = (m["executor"]["runs"] for m in fake_queue.manifests[-2:])
    assert list(first) == list(second)
    key = next(iter(first))
    assert first[key]["launch_id"] != second[key]["launch_id"]


def test_run_key_depends_on_the_job_and_the_inputs(
    tmp_path: Path, fake_queue: type[FakeQueue]
) -> None:
    ctx = _ctx(tmp_path, SubprocessExecutor())
    history = _history()
    _folds_run(ctx, _lease(), "candidate", history)
    _folds_run(ctx, _lease(job_id=uuid4()), "candidate", history)
    changed = history.set_column(
        history.schema.get_field_index("y"),
        "y",
        pa.array([v + 1.0 for v in history["y"].to_pylist()], pa.float64()),
    )
    _folds_run(ctx, _lease(), "candidate", changed)
    keys = [next(iter(m["executor"]["runs"])) for m in fake_queue.manifests[-3:]]
    assert len(set(keys)) == 3


def test_file_based_folds_equal_in_process(tmp_path: Path) -> None:
    history = _history()
    inproc = _folds_run(_ctx(tmp_path / "a"), _lease(), "candidate", history)
    files = _folds_run(_ctx(tmp_path / "b", SubprocessExecutor()), _lease(), "candidate", history)
    assert all(a.equals(b) for a, b in zip(inproc, files, strict=True))


def test_file_based_predict_needs_the_artifact(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=1, n_periods=20)
    ctx = _ctx(tmp_path, SubprocessExecutor())
    with pytest.raises(ValueError, match="artifact"):
        modelops.predict(ctx, MagicMock(), _lease(), MagicMock(), SN, inputs, quantiles=QUANTILES)


def test_file_based_fit_then_predict_releases_run_files(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=2, n_periods=40)
    ctx = _ctx(tmp_path, SubprocessExecutor())
    fitted = modelops.fit(ctx, MagicMock(), _lease(), MagicMock(), SN, inputs, seed=1)
    assert fitted.artifact_dir.is_dir() and fitted.requirements
    artifact = FetchedArtifact(
        fitted.artifact_dir, fitted.manifest, artifact_id_for("m", 1, fitted.manifest)
    )
    ref = ModelRef(SN.plugin, SN.plugin_version, SN.params, artifact=artifact)
    forecast = modelops.predict(
        ctx, MagicMock(), _lease(), MagicMock(), ref, inputs, quantiles=QUANTILES
    )
    expected = SeasonalNaive(SeasonalNaive.params_schema(season_length=5)).predict(
        inputs, quantiles=QUANTILES
    )
    assert forecast.table.equals(expected.table)
    fitted.discard()
    assert not fitted.artifact_dir.exists()


def test_version_ref_fetches_files_only_for_file_based_executors(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    ref = modelops.version_ref(
        ctx, "m", 1, plugin="p", plugin_version="1", params={}, cls=SeasonalNaive
    )
    assert ref.artifact is None
    ctx.registry.fetch_artifact.assert_not_called()  # type: ignore[attr-defined]
    files = _ctx(tmp_path, SubprocessExecutor())
    modelops.version_ref(files, "m", 1, plugin="p", plugin_version="1", params={})
    files.registry.fetch_artifact.assert_called_once_with("m", 1)  # type: ignore[attr-defined]


def test_confirm_ended_reads_the_job_state_on_a_fresh_connection(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    conn = MagicMock()
    ctx.connect.return_value = conn  # type: ignore[attr-defined]
    for state, expected in [("CANCELLED", True), ("RUNNING", False), ("PENDING", False)]:
        conn.execute.return_value.fetchone.return_value = (state,)
        assert modelops._confirm_ended(ctx, _lease()) is expected
    conn.execute.return_value.fetchone.return_value = None
    assert modelops._confirm_ended(ctx, _lease()) is None


def test_confirm_ended_is_unknown_when_the_database_is_down(tmp_path: Path) -> None:
    import psycopg

    ctx = _ctx(tmp_path)
    ctx.connect.side_effect = psycopg.OperationalError("down")  # type: ignore[attr-defined]
    assert modelops._confirm_ended(ctx, _lease()) is None


def test_runs_dir_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PEYTO_WORKDIR", str(tmp_path / "work"))
    monkeypatch.delenv("PEYTO_EXECUTOR", raising=False)
    monkeypatch.delenv("PEYTO_RUNS_DIR", raising=False)
    kwargs: dict[str, Any] = {"features": MagicMock(), "registry": MagicMock(), "image_tag": None}
    default = build_context(MagicMock(), lineage=MagicMock(), **kwargs)
    assert default.runs_root == tmp_path / "work" / "runs"
    assert default.executor.kind == "inprocess"
    monkeypatch.setenv("PEYTO_RUNS_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("PEYTO_EXECUTOR", "subprocess")
    configured = build_context(MagicMock(), lineage=MagicMock(), **kwargs)
    assert configured.runs_root == tmp_path / "shared"
    assert configured.executor.kind == "subprocess"


def test_unknown_executor_is_a_config_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PEYTO_WORKDIR", str(tmp_path))
    monkeypatch.setenv("PEYTO_EXECUTOR", "teleport")
    with pytest.raises(ConfigError, match="teleport"):
        build_context(
            MagicMock(),
            features=MagicMock(),
            registry=MagicMock(),
            image_tag=None,
            lineage=MagicMock(),
        )


def test_attempt_block_is_replaced_by_the_next_attempt(tmp_path: Path) -> None:
    first = modelops._attempt_runs(_lease(attempt=1))
    first.runs["k"] = {}
    assert modelops._attempt_runs(_lease(attempt=1)) is first
    assert modelops._attempt_runs(_lease(attempt=2)).runs == {}


def test_fingerprint_changes_with_the_image_and_profile() -> None:
    from peyto.executor.port import DEFAULT_PROFILE, ImageRef, ResourceProfile

    request = modelops._request(SN, "folds", "candidate", seed=1)
    image = ImageRef.parse(f"localhost:5000/a/b@sha256:{'ab' * 32}")
    base = modelops._fingerprint(request, "in", None, DEFAULT_PROFILE)
    assert modelops._fingerprint(request, "in", image, DEFAULT_PROFILE) != base
    assert modelops._fingerprint(request, "in", None, ResourceProfile("big", 8, 8192)) != base
    assert modelops._fingerprint(request, "other", None, DEFAULT_PROFILE) != base


def _runs(ctx: WorkerContext) -> list[Path]:
    return list(ctx.runs_root.iterdir()) if ctx.runs_root.exists() else []


def test_runs_dir_is_empty_after_a_successful_folds_run(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, SubprocessExecutor())
    _folds_run(ctx, _lease(), "candidate")
    assert _runs(ctx) == []


def test_runs_dir_is_empty_after_a_fit_is_discarded(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, SubprocessExecutor())
    inputs = make_inputs(n_series=1, n_periods=30)
    fitted = modelops.fit(ctx, MagicMock(), _lease(), MagicMock(), SN, inputs, seed=1)
    assert _runs(ctx) != []  # the artifact is still needed for registering
    fitted.discard()
    assert _runs(ctx) == []


def test_runs_dir_is_empty_after_a_failed_run(tmp_path: Path) -> None:
    from peyto.executor.port import RunFailed

    script = tmp_path / "dies.py"
    script.write_text("import sys\nsys.exit(1)\n")
    ctx = _ctx(tmp_path, SubprocessExecutor(command=[sys.executable, str(script)]))
    with pytest.raises(RunFailed):
        _folds_run(ctx, _lease(), "candidate")
    assert _runs(ctx) == []


def test_runs_dir_is_empty_after_the_lease_is_lost(tmp_path: Path) -> None:
    script = tmp_path / "sleeper.py"
    script.write_text("import time\ntime.sleep(120)\n")
    ctx = _ctx(tmp_path, SubprocessExecutor(command=[sys.executable, str(script)]))
    keeper = MagicMock()
    keeper.check.side_effect = LeaseLost("lost")
    history = _history()
    with pytest.raises(LeaseLost):
        modelops.folds(
            ctx, MagicMock(), _lease(), keeper, SN, history, _folds(history),
            seed=1, quantiles=QUANTILES, role="candidate",
        )  # fmt: skip
    assert _runs(ctx) == []


def test_a_detached_run_is_left_alone(tmp_path: Path) -> None:
    from peyto.executor.port import Detached

    script = tmp_path / "sleeper.py"
    script.write_text("import time\ntime.sleep(120)\n")
    executor = SubprocessExecutor(command=[sys.executable, str(script)], kill_grace_seconds=0.5)
    ctx = _ctx(tmp_path, executor)
    ctx.detaching.set()
    keeper = MagicMock()
    keeper.check.side_effect = LeaseLost("lost")
    history = _history()
    with pytest.raises(Detached):
        modelops.folds(
            ctx, MagicMock(), _lease(), keeper, SN, history, _folds(history),
            seed=1, quantiles=QUANTILES, role="candidate",
        )  # fmt: skip
    (run,) = _runs(ctx)
    assert (run / "in").is_dir()
    (handle,) = executor.list_runs()
    assert executor.status(handle).state == "running"
    executor.kill(handle, "test cleanup")


IMAGE = ImageRef.parse(f"registry.example.com/peyto/models@sha256:{'a' * 64}")


def test_an_image_placement_on_an_inprocess_worker_is_refused_not_ignored(tmp_path: Path) -> None:
    ref = ModelRef("seasonal_naive", SeasonalNaive.version, {}, image=IMAGE, cls=SeasonalNaive)
    history = _history()
    with pytest.raises(ImageUnavailable, match="no container executor"):
        modelops.folds(
            _ctx(tmp_path), MagicMock(), _lease(), MagicMock(), ref, history, _folds(history),
            seed=1, quantiles=QUANTILES, role="candidate",
        )  # fmt: skip


def test_the_fit_image_and_profile_reach_the_run(
    tmp_path: Path, fake_queue: type[FakeQueue]
) -> None:
    started: list[PreparedRun] = []

    class Recording(SubprocessExecutor):
        def check_image(self, image: ImageRef) -> None:
            return None

        def start(self, run: PreparedRun) -> RunHandle:
            started.append(run)
            return super().start(run)

    big = ResourceProfile("big", cpu=4, memory_mib=8192, wall_seconds=900)
    ref = ModelRef(
        "seasonal_naive", SeasonalNaive.version, {"season_length": 5},
        image=IMAGE, cls=SeasonalNaive, profile=big,
    )  # fmt: skip
    history = _history()
    ctx = _ctx(tmp_path, Recording())
    modelops.folds(
        ctx, MagicMock(), _lease(), MagicMock(), ref, history, _folds(history),
        seed=1, quantiles=QUANTILES, role="candidate",
    )  # fmt: skip
    assert [(r.image, r.profile) for r in started] == [(IMAGE, big)]
    block = fake_queue.manifests[-1]["executor"]
    assert block["fit_image"] == str(IMAGE)


def test_a_champion_run_does_not_change_the_recorded_fit_image(
    tmp_path: Path, fake_queue: type[FakeQueue]
) -> None:
    class Plain(SubprocessExecutor):
        def check_image(self, image: ImageRef) -> None:
            return None

    history = _history()
    ctx = _ctx(tmp_path, Plain())
    kwargs: dict[str, Any] = {"seed": 1, "quantiles": QUANTILES}
    candidate = ModelRef(SN.plugin, SN.plugin_version, SN.params, image=IMAGE, cls=SeasonalNaive)
    args = (ctx, MagicMock(), _lease(), MagicMock())
    modelops.folds(*args, candidate, history, _folds(history), role="candidate", **kwargs)
    modelops.folds(*args, SN, history, _folds(history), role="champion", **kwargs)
    assert fake_queue.manifests[-1]["executor"]["fit_image"] == str(IMAGE)


def test_profile_of_looks_the_name_up_only_for_file_based_executors(tmp_path: Path) -> None:
    from types import SimpleNamespace

    spec: Any = SimpleNamespace(model=SimpleNamespace(compute="nope"))
    assert modelops.profile_of(_ctx(tmp_path), spec) is DEFAULT_PROFILE
    with pytest.raises(LookupError, match="nope"):
        modelops.profile_of(_ctx(tmp_path, SubprocessExecutor()), spec)


def test_invalid_profiles_stop_the_worker_at_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PEYTO_WORKDIR", str(tmp_path))
    monkeypatch.setenv("PEYTO_EXECUTOR_PROFILES", '{"x": {"cpu": 0}}')
    with pytest.raises(ConfigError, match="non-positive"):
        build_context(
            MagicMock(),
            features=MagicMock(),
            registry=MagicMock(),
            image_tag=None,
            lineage=MagicMock(),
        )


def test_missing_image_raises_ImageUnavailable_before_start(tmp_path: Path) -> None:
    started: list[PreparedRun] = []

    class NoImage(SubprocessExecutor):
        def start(self, run: PreparedRun) -> RunHandle:
            started.append(run)
            return super().start(run)

    ref = ModelRef("seasonal_naive", SeasonalNaive.version, {}, image=IMAGE, cls=SeasonalNaive)
    inputs = make_inputs(n_series=1, n_periods=30)
    with pytest.raises(ImageUnavailable):
        modelops.fit(
            _ctx(tmp_path, NoImage()), MagicMock(), _lease(), MagicMock(), ref, inputs, seed=1
        )
    assert started == []
    assert not (tmp_path / "work" / "runs").exists() or not any(
        (tmp_path / "work" / "runs").iterdir()
    )


def test_a_fit_in_an_image_reports_the_python_and_image_it_ran_with(tmp_path: Path) -> None:
    class Accepting(SubprocessExecutor):
        def check_image(self, image: ImageRef) -> None:
            return None

    ref = ModelRef("seasonal_naive", SeasonalNaive.version, {"season_length": 5}, image=IMAGE)
    inputs = make_inputs(n_series=1, n_periods=30)
    result = modelops.fit(
        _ctx(tmp_path, Accepting()), MagicMock(), _lease(), MagicMock(), ref, inputs, seed=1
    )
    try:
        assert result.image == IMAGE
        assert result.python is not None and result.python.count(".") >= 1
        assert result.requirements and any(r.startswith("pyarrow==") for r in result.requirements)
    finally:
        result.discard()


def test_inprocess_train_records_no_model_image(tmp_path: Path) -> None:
    result = modelops.fit(
        _ctx(tmp_path), MagicMock(), _lease(), MagicMock(), SN, make_inputs(n_series=1), seed=1
    )
    assert result.image is None and result.python is None


@pytest.mark.parametrize("profiles", ['{"x": {"cpu": "4"}}', '{"x": {"isolated": "false"}}'])
def test_mistyped_profile_fields_stop_the_worker_at_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profiles: str
) -> None:
    monkeypatch.setenv("PEYTO_WORKDIR", str(tmp_path))
    monkeypatch.setenv("PEYTO_EXECUTOR_PROFILES", profiles)
    with pytest.raises(ConfigError, match="must be"):
        build_context(
            MagicMock(),
            features=MagicMock(),
            registry=MagicMock(),
            image_tag=None,
            lineage=MagicMock(),
        )
