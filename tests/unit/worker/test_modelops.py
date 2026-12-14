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


def _lost_lease_run(tmp_path: Path, job_state: str) -> WorkerContext:
    script = tmp_path / "sleeper.py"
    script.write_text("import time\ntime.sleep(120)\n")
    executor = SubprocessExecutor(command=[sys.executable, str(script)], kill_grace_seconds=0.5)
    ctx = _ctx(tmp_path, executor)
    conn = MagicMock()
    conn.execute.return_value.fetchone.return_value = (job_state,)
    object.__setattr__(ctx, "connect", lambda: conn)
    keeper = MagicMock()
    keeper.check.side_effect = LeaseLost("lost")
    history = _history()
    with pytest.raises(LeaseLost):
        modelops.folds(
            ctx, MagicMock(), _lease(), keeper, SN, history, _folds(history),
            seed=1, quantiles=QUANTILES, role="candidate",
        )  # fmt: skip
    return ctx


def test_runs_dir_is_empty_after_the_lease_is_lost_on_an_ended_job(tmp_path: Path) -> None:
    ctx = _lost_lease_run(tmp_path, "CANCELLED")
    assert _runs(ctx) == []


def test_a_lost_lease_on_a_live_job_leaves_the_run_for_its_adopter(tmp_path: Path) -> None:
    ctx = _lost_lease_run(tmp_path, "RUNNING")
    (run,) = _runs(ctx)
    assert (run / "in").is_dir()
    for handle in ctx.executor.list_runs():
        ctx.executor.kill(handle, "test cleanup")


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
SN_IMG = ModelRef(
    SN.plugin, SN.plugin_version, SN.params, image=IMAGE, cls=SeasonalNaive
)  # a run a container backend takes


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


# --- adoption, takeover, the as_of pin and confirmed kills -------------------------------------

T0 = datetime(2026, 12, 11, 8, 0, tzinfo=UTC)
T1 = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)
T2 = datetime(2026, 12, 11, 10, 0, tzinfo=UTC)


class ScriptedExecutor:
    """A detachable file-based executor that never runs anything: statuses are scripted."""

    kind = "launcher"  # a container backend: the kinds that outlive a worker are adoptable
    detachable = True
    file_based = True

    def __init__(self) -> None:
        from peyto.executor.port import RunStatus

        self.starts: list[PreparedRun] = []
        self.kills: list[str] = []
        self.cleanups: list[str] = []
        self.statuses = [RunStatus("running")]
        self.result_error: Exception | None = None

    def start(self, run: PreparedRun) -> RunHandle:
        self.starts.append(run)
        return RunHandle(
            self.kind, run.request.role, run.request.run_key, run.launch_id,
            f"ref-{len(self.starts)}", str(run.run_dir), None, datetime.now(UTC), run.queue,
        )  # fmt: skip

    def status(self, handle: RunHandle) -> Any:
        if len(self.statuses) > 1:
            return self.statuses.pop(0)
        return self.statuses[0]

    def result(self, handle: RunHandle) -> Any:
        from peyto.runner.ops import RunOutcome

        if self.result_error is not None:
            error, self.result_error = self.result_error, None  # once: the relaunch succeeds
            raise error
        return RunOutcome()

    def kill(self, handle: RunHandle, reason: str) -> None:
        self.kills.append(handle.launch_id)

    def cleanup(self, handle: RunHandle) -> None:
        self.cleanups.append(handle.launch_id)

    def attach(self, data: Any) -> RunHandle:
        return RunHandle.from_json(data)

    def check_image(self, image: ImageRef) -> None:
        return None

    def list_runs(self) -> list[RunHandle]:
        return []


def _previous(attempt: int, block: dict[str, Any] | None, outcome: str = "preempted") -> Any:
    return modelops.PreviousAttempt(attempt, outcome, T0, block)


def _detach_first_attempt(
    ctx: WorkerContext, history: pa.Table, fake_queue: type[FakeQueue], role: str = "candidate"
) -> dict[str, Any]:
    """Run attempt 1 until the worker 'stops': the run is left running, its block recorded."""
    from peyto.executor.port import Detached

    ctx.detaching.set()
    keeper = MagicMock()
    keeper.check.side_effect = LeaseLost("stopping")
    with pytest.raises(Detached):
        modelops.folds(
            ctx, MagicMock(), _lease(1), keeper, SN_IMG, history, _folds(history),
            seed=1, quantiles=QUANTILES, role=role,
        )  # fmt: skip
    ctx.detaching.clear()
    modelops._ATTEMPT.set(None)
    block: dict[str, Any] = fake_queue.manifests[-1]["executor"]
    return block


def _second_attempt(
    ctx: WorkerContext,
    monkeypatch: pytest.MonkeyPatch,
    previous: list[Any],
    history: pa.Table,
    role: str = "candidate",
) -> list[pa.Table]:
    monkeypatch.setattr(modelops, "_previous_blocks", lambda conn, lease: previous)
    return modelops.folds(
        ctx, MagicMock(), _lease(2), MagicMock(), SN_IMG, history, _folds(history),
        seed=1, quantiles=QUANTILES, role=role,
    )  # fmt: skip


def test_adopts_running_same_key(
    tmp_path: Path, fake_queue: type[FakeQueue], monkeypatch: pytest.MonkeyPatch
) -> None:
    from peyto.executor.port import RunStatus

    executor = ScriptedExecutor()
    ctx = _ctx(tmp_path, executor)
    history = _history()
    block = _detach_first_attempt(ctx, history, fake_queue)
    assert len(executor.starts) == 1
    executor.statuses = [RunStatus("running"), RunStatus("exited", exit_code=0)]
    _second_attempt(ctx, monkeypatch, [_previous(1, block)], history)
    assert len(executor.starts) == 1  # no second launch: the first is adopted and read
    assert executor.kills == []


def test_adopted_handle_recorded_with_adopted_from_in_full_block(
    tmp_path: Path, fake_queue: type[FakeQueue], monkeypatch: pytest.MonkeyPatch
) -> None:
    from peyto.executor.port import RunStatus

    executor = ScriptedExecutor()
    ctx = _ctx(tmp_path, executor)
    history = _history()
    block = _detach_first_attempt(ctx, history, fake_queue)
    executor.statuses = [RunStatus("exited", exit_code=0)]
    _second_attempt(ctx, monkeypatch, [_previous(1, block)], history)
    recorded = fake_queue.manifests[-1]["executor"]
    (key,) = recorded["runs"]
    assert recorded["runs"][key]["adopted_from"] == 1
    assert recorded["runs"][key]["launch_id"] == next(iter(block["runs"].values()))["launch_id"]
    assert set(recorded) == {"fit_image", "inputs_as_of", "runs"}  # the whole block, always


def test_adopts_exited_ok_result(
    tmp_path: Path, fake_queue: type[FakeQueue], monkeypatch: pytest.MonkeyPatch
) -> None:
    from peyto.executor.port import RunStatus

    executor = ScriptedExecutor()
    ctx = _ctx(tmp_path, executor)
    history = _history()
    block = _detach_first_attempt(ctx, history, fake_queue)
    executor.statuses = [RunStatus("exited", exit_code=0)]
    _second_attempt(ctx, monkeypatch, [_previous(1, block)], history)
    assert len(executor.starts) == 1


@pytest.mark.parametrize("state", ["error", "oom", "gone"])
def test_does_not_adopt_error_or_oom_relaunches_with_reuse(
    state: str, tmp_path: Path, fake_queue: type[FakeQueue], monkeypatch: pytest.MonkeyPatch
) -> None:
    from peyto.executor.port import RunFailed, RunStatus

    executor = ScriptedExecutor()
    ctx = _ctx(tmp_path, executor)
    history = _history()
    block = _detach_first_attempt(ctx, history, fake_queue)
    (key, entry), *_ = block["runs"].items()
    folds_dir = tmp_path / "work" / "runs" / key / "launches" / entry["launch_id"] / "out" / "folds"
    folds_dir.mkdir(parents=True)
    if state == "gone":
        executor.statuses = [RunStatus("gone"), RunStatus("exited", exit_code=0)]
    else:
        code = 1 if state == "error" else 137
        executor.statuses = [RunStatus("exited", exit_code=code), RunStatus("exited", exit_code=0)]
        executor.result_error = RunFailed("it failed")
    _second_attempt(ctx, monkeypatch, [_previous(1, block)], history)
    assert len(executor.starts) == 2
    relaunch = executor.starts[1].request
    assert relaunch.reuse == (f"launches/{entry['launch_id']}/out/folds",)
    assert relaunch.run_key == key and executor.starts[1].launch_id != entry["launch_id"]
    assert entry["launch_id"] in executor.cleanups  # the superseded container goes with the run


def test_takeover_kills_earlier_handle_of_same_role(
    tmp_path: Path, fake_queue: type[FakeQueue], monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = ScriptedExecutor()
    ctx = _ctx(tmp_path, executor)
    history = _history()
    block = _detach_first_attempt(ctx, history, fake_queue)
    (old_key, old), *_ = block["runs"].items()
    changed = history.slice(0, history.num_rows - 2)  # other inputs: another run key
    keeper = MagicMock()
    monkeypatch.setattr(modelops, "_previous_blocks", lambda c, lease: [_previous(1, block)])
    from peyto.executor.port import RunStatus

    executor.statuses = [RunStatus("exited", exit_code=0)]
    modelops.folds(
        ctx, MagicMock(), _lease(2), keeper, SN_IMG, changed, _folds(changed),
        seed=1, quantiles=QUANTILES, role="candidate",
    )  # fmt: skip
    assert old["launch_id"] in executor.kills and old["launch_id"] in executor.cleanups
    assert len(executor.starts) == 2 and executor.starts[1].request.run_key != old_key
    assert not (tmp_path / "work" / "runs" / old_key).exists()


def test_takeover_leaves_other_roles_alone(
    tmp_path: Path, fake_queue: type[FakeQueue], monkeypatch: pytest.MonkeyPatch
) -> None:
    from peyto.executor.port import RunStatus

    executor = ScriptedExecutor()
    ctx = _ctx(tmp_path, executor)
    history = _history()
    block = _detach_first_attempt(ctx, history, fake_queue, role="champion")
    executor.statuses = [RunStatus("exited", exit_code=0)]
    _second_attempt(ctx, monkeypatch, [_previous(1, block)], history, role="candidate")
    assert executor.kills == []


def test_inputs_as_of_pinned_after_preemption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx(tmp_path, ScriptedExecutor())
    lease = Lease(_lease(2).job, "w1", 2, T2)
    block = {"inputs_as_of": modelops.format_ts(T0), "runs": {}}
    monkeypatch.setattr(modelops, "_previous_blocks", lambda c, lz: [_previous(1, block)])
    assert modelops.inputs_as_of(ctx, MagicMock(), lease) == T0
    assert modelops._attempt_runs(lease).inputs_as_of == modelops.format_ts(T0)


def test_inputs_as_of_falls_back_to_the_previous_rows_as_of(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx(tmp_path, ScriptedExecutor())
    lease = Lease(_lease(2).job, "w1", 2, T2)
    monkeypatch.setattr(modelops, "_previous_blocks", lambda c, lz: [_previous(1, {"runs": {}})])
    assert modelops.inputs_as_of(ctx, MagicMock(), lease) == T0


@pytest.mark.parametrize("outcome", ["FAILED", "lease_expired", "deferred", None])
def test_inputs_as_of_fresh_after_failure(
    outcome: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx(tmp_path, ScriptedExecutor())
    lease = Lease(_lease(2).job, "w1", 2, T2)
    block = {"inputs_as_of": modelops.format_ts(T0), "runs": {}}
    monkeypatch.setattr(
        modelops, "_previous_blocks", lambda c, lz: [_previous(1, block, outcome or "")]
    )
    assert modelops.inputs_as_of(ctx, MagicMock(), lease) == T2


def test_inputs_as_of_without_a_block_is_fresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx(tmp_path, ScriptedExecutor())
    lease = Lease(_lease(2).job, "w1", 2, T2)
    monkeypatch.setattr(modelops, "_previous_blocks", lambda c, lz: [_previous(1, None)])
    assert modelops.inputs_as_of(ctx, MagicMock(), lease) == T2


def test_inputs_as_of_chains_across_two_preemptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx(tmp_path, ScriptedExecutor())
    first = {"inputs_as_of": modelops.format_ts(T0), "runs": {}}
    second_lease = Lease(_lease(2).job, "w1", 2, T1)
    monkeypatch.setattr(modelops, "_previous_blocks", lambda c, lz: [_previous(1, first)])
    assert modelops.inputs_as_of(ctx, MagicMock(), second_lease) == T0
    second = modelops._attempt_runs(second_lease).block()  # what attempt 2 recorded
    third_lease = Lease(_lease(3).job, "w1", 3, T2)
    monkeypatch.setattr(
        modelops,
        "_previous_blocks",
        lambda c, lz: [_previous(2, second), _previous(1, first)],
    )
    assert modelops.inputs_as_of(ctx, MagicMock(), third_lease) == T0


def test_inputs_as_of_is_lease_as_of_for_an_inprocess_worker(tmp_path: Path) -> None:
    conn = MagicMock()
    lease = Lease(_lease(2).job, "w1", 2, T2)
    assert modelops.inputs_as_of(_ctx(tmp_path), conn, lease) == T2
    conn.execute.assert_not_called()


def test_confirm_ended_none_when_db_unreachable(tmp_path: Path) -> None:
    import psycopg

    for error in (psycopg.OperationalError("down"), OSError("no route")):
        ctx = _ctx(tmp_path)

        def broken(error: Exception = error) -> Any:
            raise error

        object.__setattr__(ctx, "connect", broken)
        assert modelops._confirm_ended(ctx, _lease()) is None


@pytest.mark.parametrize(
    ("state", "ended"),
    [
        ("CANCELLED", True),
        ("FAILED", True),
        ("SUCCEEDED", True),
        ("RUNNING", False),
        ("PENDING", False),
    ],
)
def test_confirm_ended_reads_the_job_state(tmp_path: Path, state: str, ended: bool) -> None:
    conn = MagicMock()
    conn.execute.return_value.fetchone.return_value = (state,)
    ctx = _ctx(tmp_path)
    object.__setattr__(ctx, "connect", lambda: conn)
    assert modelops._confirm_ended(ctx, _lease()) is ended


def test_the_drain_is_told_when_a_run_starts_and_ends(
    tmp_path: Path, fake_queue: type[FakeQueue]
) -> None:
    from peyto.executor.port import RunStatus

    executor = ScriptedExecutor()
    executor.statuses = [RunStatus("exited", exit_code=0)]
    ctx = _ctx(tmp_path, executor)
    drain = MagicMock()
    ctx.attach_drain(drain)
    history = _history()
    modelops.folds(
        ctx, MagicMock(), _lease(1), MagicMock(), SN_IMG, history, _folds(history),
        seed=1, quantiles=QUANTILES, role="candidate",
    )  # fmt: skip
    drain.run_started.assert_called_once()
    drain.run_finished.assert_called_once()


# --- review fixes: transient errors, takeover, the pin, provisional records ---------------------


def test_a_transient_executor_error_during_the_wait_keeps_the_container_and_its_files(
    tmp_path: Path, fake_queue: type[FakeQueue]
) -> None:
    from peyto.executor.port import ExecutorUnavailable

    executor = ScriptedExecutor()
    ctx = _ctx(tmp_path, executor)

    def unreachable(handle: RunHandle) -> Any:
        raise ExecutorUnavailable("the launcher restarted")

    executor.status = unreachable  # type: ignore[method-assign]
    history = _history()
    with pytest.raises(ExecutorUnavailable):
        modelops.folds(
            ctx, MagicMock(), _lease(1), MagicMock(), SN_IMG, history, _folds(history),
            seed=1, quantiles=QUANTILES, role="candidate",
        )  # fmt: skip
    assert executor.cleanups == [] and executor.kills == []  # a healthy run is not touched
    (run,) = _runs(ctx)
    assert (run / "in").is_dir()


def test_the_run_is_recorded_before_the_start_so_a_timed_out_start_can_be_adopted(
    tmp_path: Path, fake_queue: type[FakeQueue]
) -> None:
    from peyto.executor.port import ExecutorUnavailable

    executor = ScriptedExecutor()

    def times_out(run: PreparedRun) -> RunHandle:
        raise ExecutorUnavailable("the launcher timed out")

    executor.start = times_out  # type: ignore[method-assign]
    ctx = _ctx(tmp_path, executor)
    history = _history()
    with pytest.raises(ExecutorUnavailable):
        modelops.folds(
            ctx, MagicMock(), _lease(1), MagicMock(), SN_IMG, history, _folds(history),
            seed=1, quantiles=QUANTILES, role="candidate",
        )  # fmt: skip
    ((key, entry),) = fake_queue.manifests[-1]["executor"]["runs"].items()
    assert entry["ref"] == "" and entry["kind"] == "launcher" and entry["role"] == "candidate"
    assert len(key) == 32 and len(entry["launch_id"]) == 16


def test_a_provisional_entry_is_adopted_when_its_container_exists(
    tmp_path: Path, fake_queue: type[FakeQueue], monkeypatch: pytest.MonkeyPatch
) -> None:
    from peyto.executor.port import ExecutorUnavailable, RunStatus

    executor = ScriptedExecutor()
    real_start = executor.start

    def times_out_after_creating(run: PreparedRun) -> RunHandle:
        real_start(run)  # the container exists, but the answer never arrived
        raise ExecutorUnavailable("timed out")

    executor.start = times_out_after_creating  # type: ignore[method-assign]
    ctx = _ctx(tmp_path, executor)
    history = _history()
    with pytest.raises(ExecutorUnavailable):
        modelops.folds(
            ctx, MagicMock(), _lease(1), MagicMock(), SN_IMG, history, _folds(history),
            seed=1, quantiles=QUANTILES, role="candidate",
        )  # fmt: skip
    block = fake_queue.manifests[-1]["executor"]
    modelops._ATTEMPT.set(None)
    executor.start = real_start  # type: ignore[method-assign]
    executor.statuses = [RunStatus("exited", exit_code=0)]
    _second_attempt(ctx, monkeypatch, [_previous(1, block)], history)
    assert len(executor.starts) == 1  # found and adopted, not started a second time


def test_a_subprocess_run_is_never_adopted(
    tmp_path: Path, fake_queue: type[FakeQueue], monkeypatch: pytest.MonkeyPatch
) -> None:
    from peyto.executor.port import RunStatus

    executor = ScriptedExecutor()
    ctx = _ctx(tmp_path, executor)
    history = _history()
    block = _detach_first_attempt(ctx, history, fake_queue)
    executor.kind = "subprocess"  # type: ignore[misc, assignment]
    executor.statuses = [RunStatus("exited", exit_code=0)]
    block = {**block, "runs": {k: {**v, "kind": "subprocess"} for k, v in block["runs"].items()}}
    _second_attempt(ctx, monkeypatch, [_previous(1, block)], history)
    assert len(executor.starts) == 2  # a child died with its worker: a new one starts
    assert executor.kills == []


def _two_runs_block(
    ctx: WorkerContext, executor: ScriptedExecutor, fake_queue: type[FakeQueue], history: pa.Table
) -> dict[str, Any]:
    """Attempt 1 ran an incremental-like K1 (role train) and then a fallback full fit K2."""
    first = _detach_first_attempt(ctx, history, fake_queue, role="train")
    other = history.slice(0, history.num_rows - 2)
    ctx.detaching.set()
    keeper = MagicMock()
    keeper.check.side_effect = LeaseLost("stopping")
    from peyto.executor.port import Detached

    with pytest.raises(Detached):
        modelops.folds(
            ctx, MagicMock(), _lease(1), keeper, SN_IMG, other, _folds(other),
            seed=1, quantiles=QUANTILES, role="train",
        )  # fmt: skip
    ctx.detaching.clear()
    modelops._ATTEMPT.set(None)
    second: dict[str, Any] = fake_queue.manifests[-1]["executor"]
    block = {**second, "runs": {**first["runs"], **second["runs"]}}  # one attempt's block
    assert len(block["runs"]) == 2
    return block


def test_takeover_keeps_a_later_run_of_the_same_role_the_job_may_still_reach(
    tmp_path: Path, fake_queue: type[FakeQueue], monkeypatch: pytest.MonkeyPatch
) -> None:
    from peyto.executor.port import RunStatus

    executor = ScriptedExecutor()
    ctx = _ctx(tmp_path, executor)
    history = _history()
    block = _two_runs_block(ctx, executor, fake_queue, history)
    first_key = min(block["runs"], key=lambda k: block["runs"][k]["started_at"])
    second_key = max(block["runs"], key=lambda k: block["runs"][k]["started_at"])
    executor.statuses = [RunStatus("exited", exit_code=0)]
    # Attempt 2 retries the first run (K1): the later fallback run (K2) must survive.
    _second_attempt(ctx, monkeypatch, [_previous(1, block)], history, role="train")
    killed = {block["runs"][k]["launch_id"] for k in (first_key, second_key)}
    assert block["runs"][second_key]["launch_id"] not in executor.kills
    assert executor.kills == [] and killed


def test_takeover_kills_runs_started_before_the_one_that_replaces_them(
    tmp_path: Path, fake_queue: type[FakeQueue], monkeypatch: pytest.MonkeyPatch
) -> None:
    from peyto.executor.port import RunStatus

    executor = ScriptedExecutor()
    ctx = _ctx(tmp_path, executor)
    history = _history()
    block = _two_runs_block(ctx, executor, fake_queue, history)
    first_key = min(block["runs"], key=lambda k: block["runs"][k]["started_at"])
    second_key = max(block["runs"], key=lambda k: block["runs"][k]["started_at"])
    other = history.slice(0, history.num_rows - 2)
    executor.statuses = [RunStatus("exited", exit_code=0)]
    monkeypatch.setattr(modelops, "_previous_blocks", lambda c, lz: [_previous(1, block)])
    modelops.folds(  # attempt 2 goes straight to the full fit: K1 is superseded, K2 adopted
        ctx, MagicMock(), _lease(2), MagicMock(), SN_IMG, other, _folds(other),
        seed=1, quantiles=QUANTILES, role="train",
    )  # fmt: skip
    assert executor.kills == [block["runs"][first_key]["launch_id"]]
    assert block["runs"][second_key]["launch_id"] not in executor.kills


def test_a_new_key_supersedes_every_run_of_the_role() -> None:
    runs = {
        "k1": {"role": "train", "started_at": "2026-12-12T00:00:01Z"},
        "k2": {"role": "train", "started_at": "2026-12-12T00:00:02Z"},
        "kc": {"role": "candidate", "started_at": "2026-12-12T00:00:00Z"},
    }
    assert modelops._superseded_keys(runs, "k9", "train") == ["k1", "k2"]
    assert modelops._superseded_keys(runs, "k1", "train") == []
    assert modelops._superseded_keys(runs, "k2", "train") == ["k1"]


def test_inputs_as_of_is_recorded_as_soon_as_it_is_computed(
    tmp_path: Path, fake_queue: type[FakeQueue], monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx(tmp_path, ScriptedExecutor())
    lease = Lease(_lease(1).job, "w1", 1, T1)
    monkeypatch.setattr(modelops, "_previous_blocks", lambda c, lz: [])
    modelops.inputs_as_of(ctx, MagicMock(), lease)
    assert fake_queue.manifests[-1]["executor"]["inputs_as_of"] == modelops.format_ts(T1)


def test_the_pin_survives_a_preemption_before_the_first_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx(tmp_path, ScriptedExecutor())
    pinned = {"inputs_as_of": modelops.format_ts(T0), "runs": {}}
    lease3 = Lease(_lease(3).job, "w1", 3, T2)
    # Attempt 2 was preempted before it recorded anything; attempt 1 holds the pin.
    monkeypatch.setattr(
        modelops, "_previous_blocks", lambda c, lz: [_previous(2, None), _previous(1, pinned)]
    )
    assert modelops.inputs_as_of(ctx, MagicMock(), lease3) == T0
    # ... but a failed attempt in between ends the chain.
    monkeypatch.setattr(
        modelops,
        "_previous_blocks",
        lambda c, lz: [_previous(2, None, "FAILED"), _previous(1, pinned)],
    )
    assert modelops.inputs_as_of(ctx, MagicMock(), Lease(_lease(3).job, "w1", 3, T2)) == T2


def _manifest_entry(run_dir: Path, launch_id: str = "0123456789abcdef") -> dict[str, Any]:
    return {
        "kind": "launcher", "role": "train", "ref": "r", "run_dir": str(run_dir),
        "launch_id": launch_id, "image": None, "started_at": T0.isoformat(),
        "adopted_from": None,
    }  # fmt: skip


def test_takeover_never_deletes_a_run_dir_outside_the_runs_root(tmp_path: Path) -> None:
    old_key = "d" * 32
    victim = tmp_path / "elsewhere" / old_key
    victim.mkdir(parents=True)
    (victim / "keep.txt").write_text("precious")
    block = {"runs": {old_key: _manifest_entry(victim)}}
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    modelops._takeover(
        ScriptedExecutor(), [_previous(1, block)], "e" * 32, "train", "experiment", runs_root
    )
    assert (victim / "keep.txt").read_text() == "precious"


def test_takeover_skips_a_manifest_entry_with_a_malformed_launch_id(tmp_path: Path) -> None:
    old_key = "d" * 32
    executor = ScriptedExecutor()
    block = {"runs": {old_key: _manifest_entry(tmp_path / old_key, launch_id="../../x")}}
    modelops._takeover(executor, [_previous(1, block)], "e" * 32, "train", "experiment", tmp_path)
    assert executor.kills == [] and executor.cleanups == []


def test_reusable_ignores_a_malformed_launch_id_in_the_manifest(tmp_path: Path) -> None:
    key = "d" * 32
    (tmp_path / "launches").mkdir()
    (tmp_path / "launches" / "..").mkdir(exist_ok=True)
    block = {"runs": {key: _manifest_entry(tmp_path, launch_id="../..")}}
    assert modelops._reusable([_previous(1, block)], key, tmp_path) == ()


def test_a_model_without_an_image_runs_in_the_worker_on_a_container_backend(
    tmp_path: Path,
) -> None:
    executor = ScriptedExecutor()  # kind "launcher": it would only run images
    history = _history()
    tables = _folds_run(_ctx(tmp_path, executor), _lease(), "candidate", history)
    inproc = _folds_run(_ctx(tmp_path / "b"), _lease(), "candidate", history)
    assert executor.starts == []
    assert all(a.equals(b) for a, b in zip(tables, inproc, strict=True))
