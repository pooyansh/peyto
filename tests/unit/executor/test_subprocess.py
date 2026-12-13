"""The subprocess executor: the file contract in a child process."""

from __future__ import annotations

import json
import os
import sys
import textwrap
import time
from pathlib import Path

import pytest
from fakes import make_request

from peyto.executor.port import ImageRef, ImageUnavailable, PreparedRun, RunHandle
from peyto.executor.rundir import materialize, out_dir, stage_inputs
from peyto.executor.subprocess import SubprocessExecutor
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.registry.port import FetchedArtifact, artifact_id_for
from peyto.testing import make_inputs

LAUNCH = "0123456789abcdef"
TIMEOUT = 90.0


def _prepare(root: Path, op: str = "fit", artifact: FetchedArtifact | None = None) -> PreparedRun:
    inputs = make_inputs(n_series=2, n_periods=40)
    request = make_request(inputs, op, artifact_id=None if artifact is None else "m:1:x")
    staged = stage_inputs(root, history=inputs.history, artifact=artifact)
    directory = materialize(staged, root, request, LAUNCH)
    return PreparedRun(request, LAUNCH, directory)


def _until_done(executor: SubprocessExecutor, handle: RunHandle) -> None:
    deadline = time.monotonic() + TIMEOUT
    while executor.status(handle).state == "running":
        assert time.monotonic() < deadline, "the child did not finish"
        time.sleep(0.1)


def test_fit_then_predict_through_files(tmp_path: Path) -> None:
    executor = SubprocessExecutor()
    handle = executor.start(_prepare(tmp_path / "fit"))
    _until_done(executor, handle)
    fitted = executor.result(handle)
    assert fitted.artifact is not None and fitted.artifact_dir is not None
    artifact = FetchedArtifact(
        fitted.artifact_dir, fitted.artifact, artifact_id_for("m", 1, fitted.artifact)
    )

    predict = executor.start(_prepare(tmp_path / "predict", "predict", artifact))
    _until_done(executor, predict)
    forecast = executor.result(predict).forecast
    inputs = make_inputs(n_series=2, n_periods=40)
    expected = SeasonalNaive(SeasonalNaive.params_schema(season_length=5)).predict(
        inputs, quantiles=(0.1, 0.5, 0.9)
    )
    assert forecast is not None and forecast.table.equals(expected.table)


def test_child_env_has_no_dsn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PEYTO_APP_DSN", "postgresql://u:secretdsn@db/x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secretaws")
    script = tmp_path / "envdump.py"
    script.write_text(
        textwrap.dedent(
            """
            import json, os, sys
            from pathlib import Path
            run, launch = Path(sys.argv[3]), sys.argv[5]
            out = run / "launches" / launch / "out"
            out.mkdir(parents=True, exist_ok=True)
            (out / "env.json").write_text(json.dumps(dict(os.environ)))
            (out / "exit_code").write_text("0")
            """
        )
    )
    executor = SubprocessExecutor(command=[sys.executable, str(script)])
    run = _prepare(tmp_path / "runs")
    handle = executor.start(run)
    _until_done(executor, handle)
    dumped = json.loads((out_dir(run.run_dir, LAUNCH) / "env.json").read_text())
    assert {"PATH", "HOME", "PYTHONUNBUFFERED"} <= set(dumped)
    assert not any(k.startswith(("PEYTO_", "AWS_")) for k in dumped)
    assert "secretdsn" not in json.dumps(dumped) and "secretaws" not in json.dumps(dumped)


def test_kill_terminates_child(tmp_path: Path) -> None:
    script = tmp_path / "sleeper.py"
    script.write_text("import time\ntime.sleep(120)\n")
    executor = SubprocessExecutor(command=[sys.executable, str(script)], kill_grace_seconds=0.5)
    handle = executor.start(_prepare(tmp_path / "runs"))
    assert executor.status(handle).state == "running"
    executor.kill(handle, "test")
    executor.kill(handle, "test again")  # idempotent
    _until_done(executor, handle)
    status = executor.status(handle)
    assert status.state == "exited" and status.exit_code != 0
    with pytest.raises(ProcessLookupError):
        os.kill(int(handle.ref), 0)


def test_attach_after_executor_restart(tmp_path: Path) -> None:
    first = SubprocessExecutor()
    handle = first.start(_prepare(tmp_path / "runs"))
    _until_done(first, handle)
    restarted = SubprocessExecutor()  # no memory of the child
    attached = restarted.attach(handle.to_json())
    assert restarted.status(attached).state == "exited"
    assert restarted.result(attached).artifact is not None


def test_attach_to_a_running_child_after_restart(tmp_path: Path) -> None:
    script = tmp_path / "sleeper.py"
    script.write_text("import time\ntime.sleep(120)\n")
    first = SubprocessExecutor(command=[sys.executable, str(script)], kill_grace_seconds=0.5)
    handle = first.start(_prepare(tmp_path / "runs"))
    other = SubprocessExecutor(kill_grace_seconds=0.5)
    attached = other.attach(handle.to_json())
    assert other.status(attached).state == "running"
    other.kill(attached, "cleanup")
    _until_done(first, handle)


def test_cleanup_removes_the_launch_directory(tmp_path: Path) -> None:
    executor = SubprocessExecutor()
    run = _prepare(tmp_path / "runs")
    handle = executor.start(run)
    _until_done(executor, handle)
    executor.cleanup(handle)
    assert not (run.run_dir / "launches" / LAUNCH).exists()
    assert (run.run_dir / "in").is_dir()
    assert executor.list_runs() == []


def test_subprocess_is_not_detachable() -> None:
    # A child dies with its worker container and a pid means nothing in another one.
    assert SubprocessExecutor.detachable is False and SubprocessExecutor.file_based is True


def test_image_placement_is_refused() -> None:
    ref = ImageRef.parse(f"localhost:5000/x/y@sha256:{'ab' * 32}")
    with pytest.raises(ImageUnavailable):
        SubprocessExecutor().check_image(ref)
