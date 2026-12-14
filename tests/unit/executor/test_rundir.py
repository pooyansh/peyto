"""Run-directory layout and reading outputs back without trusting them."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from fakes import make_request

from peyto.executor.port import ExecutorUnavailable, RunFailed, RunStatus
from peyto.executor.rundir import (
    materialize,
    max_artifact_bytes,
    max_artifact_files,
    max_output_entries,
    new_launch_id,
    out_dir,
    read_outcome,
    stage_inputs,
)
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.registry.port import FetchedArtifact, artifact_id_for
from peyto.runner.contract import Fold
from peyto.runner.main import run_dir
from peyto.runner.tables import input_fingerprint, write_table
from peyto.testing import make_inputs

LAUNCH = "0123456789abcdef"
OK = RunStatus("exited", exit_code=0)


def _exits(code: int) -> None:
    return None


def _prepare(root: Path, op: str = "fit", **overrides: Any) -> Path:
    inputs = make_inputs(n_series=2, n_periods=40)
    request = make_request(inputs, op, **overrides)
    staged = stage_inputs(root, history=inputs.history)
    return materialize(staged, root, request, LAUNCH)


def _run(directory: Path) -> None:
    run_dir(directory, LAUNCH, plugins={"seasonal_naive": SeasonalNaive}, exit_fn=_exits)


def _folds(op_inputs: Any) -> tuple[Fold, ...]:
    ds = sorted(set(op_inputs.history["ds"].to_pylist()))
    return tuple(Fold(o, (ds[ds.index(o) + 1],), (1,)) for o in ds[-6:-3])


def test_materialize_layout(tmp_path: Path) -> None:
    directory = _prepare(tmp_path)
    assert directory == tmp_path / ("c" * 32)
    assert (directory / "in" / "request.json").is_file()
    assert (directory / "in" / "history.arrow").is_file()
    assert out_dir(directory, LAUNCH).is_dir()
    assert [p.name for p in tmp_path.iterdir()] == ["c" * 32]  # staging is gone


def test_materialize_keeps_inputs_of_an_earlier_launch(tmp_path: Path) -> None:
    directory = _prepare(tmp_path)
    before = (directory / "in" / "history.arrow").stat().st_ino
    inputs = make_inputs(n_series=2, n_periods=40)
    staged = stage_inputs(tmp_path, history=inputs.history)
    materialize(staged, tmp_path, make_request(inputs), "fedcba9876543210")
    assert (directory / "in" / "history.arrow").stat().st_ino == before
    assert out_dir(directory, "fedcba9876543210").is_dir()
    assert [p.name for p in tmp_path.iterdir()] == ["c" * 32]


def test_stage_inputs_fingerprint_matches_the_directory(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=2, n_periods=20)
    staged = stage_inputs(tmp_path, history=inputs.history)
    assert staged.fingerprint == input_fingerprint(staged.root / "in")


def test_stage_inputs_links_the_artifact(tmp_path: Path) -> None:
    source = tmp_path / "model"
    model = SeasonalNaive(SeasonalNaive.params_schema(season_length=5))
    manifest = model.save(str(source))
    artifact = FetchedArtifact(source, manifest, artifact_id_for("m", 1, manifest))
    inputs = make_inputs(n_series=1, n_periods=10)
    staged = stage_inputs(tmp_path / "runs", history=inputs.history, artifact=artifact)
    staged_file = staged.root / "in" / "artifact" / "params.json"
    assert staged_file.is_file()
    staged_file.write_text("tampered")
    assert (source / "params.json").read_text() != "tampered"  # the registry's file is untouched
    document = json.loads((staged.root / "in" / "artifact_manifest.json").read_text())
    assert document["plugin"] == "seasonal_naive"


def test_new_launch_id_is_16_hex() -> None:
    first, second = new_launch_id(), new_launch_id()
    assert len(first) == 16 and int(first, 16) >= 0 and first != second


def test_read_outcome_returns_a_fit(tmp_path: Path) -> None:
    directory = _prepare(tmp_path)
    _run(directory)
    outcome = read_outcome(directory, LAUNCH, OK)
    assert outcome.artifact is not None and outcome.artifact_dir is not None
    assert outcome.requirements


def test_read_outcome_returns_validated_folds(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=2, n_periods=40)
    directory = _prepare(tmp_path, "folds", folds=_folds(inputs))
    _run(directory)
    outcome = read_outcome(directory, LAUNCH, OK)
    assert len(outcome.folds) == 3 and list(outcome.folds) == list(outcome.fold_order)


def test_read_outcome_validates_forecast_schema(tmp_path: Path) -> None:
    directory = _prepare(tmp_path, "predict")
    _run(directory)  # no artifact: the run fails; hand-write a result instead
    out = out_dir(directory, LAUNCH)
    document = json.loads((out / "result.json").read_text())
    document.update(status="ok", error=None, outputs={"forecast": "forecast.arrow"})
    (out / "result.json").write_text(json.dumps(document))
    write_table(out / "forecast.arrow", pa.table({"x": [1, 2, 3]}))
    with pytest.raises(RunFailed, match="model output invalid"):
        read_outcome(directory, LAUNCH, OK)


def test_read_outcome_refuses_symlink(tmp_path: Path) -> None:
    directory = _prepare(tmp_path)
    _run(directory)
    out = out_dir(directory, LAUNCH)
    (out / "artifact" / "evil").symlink_to("/etc/hostname")
    with pytest.raises(RunFailed, match="symlink"):
        read_outcome(directory, LAUNCH, OK)


def test_read_outcome_size_cap(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=2, n_periods=40)
    directory = _prepare(tmp_path, "folds", folds=_folds(inputs))
    _run(directory)
    with pytest.raises(RunFailed, match="too large"):
        read_outcome(directory, LAUNCH, OK, max_bytes=100)


def test_read_outcome_checks_fold_count(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=2, n_periods=40)
    directory = _prepare(tmp_path, "folds", folds=_folds(inputs))
    _run(directory)
    out = out_dir(directory, LAUNCH)
    document = json.loads((out / "result.json").read_text())
    document["outputs"]["folds"] = document["outputs"]["folds"][:1]
    (out / "result.json").write_text(json.dumps(document))
    with pytest.raises(RunFailed, match="expected 3 folds"):
        read_outcome(directory, LAUNCH, OK)


def test_read_outcome_error_result_names_the_exception(tmp_path: Path) -> None:
    directory = _prepare(tmp_path, params={"season_length": -1})
    _run(directory)
    with pytest.raises(RunFailed, match=r"ValidationError: ") as caught:
        read_outcome(directory, LAUNCH, RunStatus("exited", exit_code=4))
    assert caught.value.category == "input"


def test_missing_result_exit_137_oom(tmp_path: Path) -> None:
    directory = _prepare(tmp_path)
    with pytest.raises(RunFailed, match="out of memory"):
        read_outcome(directory, LAUNCH, RunStatus("exited", exit_code=137))
    with pytest.raises(RunFailed, match="out of memory"):
        read_outcome(directory, LAUNCH, RunStatus("exited", exit_code=1, oom=True))


def test_missing_result_exit_143_is_transient(tmp_path: Path) -> None:
    directory = _prepare(tmp_path)
    with pytest.raises(ExecutorUnavailable):
        read_outcome(directory, LAUNCH, RunStatus("exited", exit_code=143))


def test_missing_result_other_exit_names_the_code(tmp_path: Path) -> None:
    directory = _prepare(tmp_path)
    with pytest.raises(RunFailed, match="code 1"):
        read_outcome(directory, LAUNCH, RunStatus("exited", exit_code=1))


class _Sorted(SeasonalNaive):
    """Answers with sorted quantile columns plus an extra one, whatever was asked."""

    def predict(self, inputs: Any, *, quantiles: Any = (0.5,)) -> Any:
        return super().predict(inputs, quantiles=sorted({*quantiles, 0.99}))


@pytest.mark.parametrize("executor", ["inprocess", "files"])
def test_predict_accepts_the_quantiles_the_plugin_answered_with(
    tmp_path: Path, executor: str
) -> None:
    from peyto.executor.inprocess import InProcessExecutor
    from peyto.executor.port import PreparedRun
    from peyto.runner.ops import Workspace

    inputs = make_inputs(n_series=2, n_periods=30)
    request = make_request(inputs, "predict", quantiles=(0.9, 0.1, 0.5))
    model = _Sorted(_Sorted.params_schema(season_length=5))
    plugins = {"seasonal_naive": _Sorted}
    if executor == "inprocess":
        run = PreparedRun(
            request, LAUNCH, tmp_path / "x",
            workspace=Workspace(request, inputs.history, loaded=model), plugins=plugins,
        )  # fmt: skip
        runner = InProcessExecutor()
        forecast = runner.result(runner.start(run)).forecast
    else:
        staged = stage_inputs(tmp_path, history=inputs.history)
        directory = materialize(staged, tmp_path, request, LAUNCH)
        manifest = model.save(str(tmp_path / "m"))
        (directory / "in" / "artifact").symlink_to(tmp_path / "m")
        (directory / "in" / "artifact_manifest.json").write_text(json.dumps(manifest.to_json()))
        run_dir(directory, LAUNCH, plugins=plugins, exit_fn=_exits)
        forecast = read_outcome(directory, LAUNCH, OK).forecast
    assert forecast is not None
    assert forecast.quantiles == (0.1, 0.5, 0.9, 0.99)
    assert forecast.table.column_names[-4:] == ["q10", "q50", "q90", "q99"]


_HANG_GUARD_SECONDS = 5.0


def _fails_fast(call: Callable[[], object], fifo: Path) -> BaseException:
    """Run ``call`` in a thread; a hang is released and reported as a test failure."""
    caught: list[BaseException] = []

    def target() -> None:
        try:
            call()
        except BaseException as exc:
            caught.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(_HANG_GUARD_SECONDS)
    if thread.is_alive():
        release = os.open(fifo, os.O_RDWR)  # unblocks the reader so the thread can end
        os.close(release)
        thread.join(_HANG_GUARD_SECONDS)
        pytest.fail(f"read_outcome blocked on the FIFO {fifo.name}")
    assert caught, "expected a failure"
    return caught[0]


def _replace_with_fifo(path: Path) -> None:
    path.unlink()
    os.mkfifo(path)


def test_read_outcome_refuses_fifo_result(tmp_path: Path) -> None:
    directory = _prepare(tmp_path)
    _run(directory)
    result = out_dir(directory, LAUNCH) / "result.json"
    _replace_with_fifo(result)
    error = _fails_fast(lambda: read_outcome(directory, LAUNCH, OK), result)
    assert isinstance(error, RunFailed) and "not a regular file" in str(error)


def test_read_outcome_refuses_fifo_in_the_artifact(tmp_path: Path) -> None:
    directory = _prepare(tmp_path)
    _run(directory)
    fifo = out_dir(directory, LAUNCH) / "artifact" / "pipe"
    os.mkfifo(fifo)
    error = _fails_fast(lambda: read_outcome(directory, LAUNCH, OK), fifo)
    assert isinstance(error, RunFailed) and "not a regular file" in str(error)


def test_read_outcome_refuses_fifo_fold_file(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=2, n_periods=40)
    directory = _prepare(tmp_path, "folds", folds=_folds(inputs))
    _run(directory)
    fold = next((out_dir(directory, LAUNCH) / "folds").glob("*.arrow"))
    _replace_with_fifo(fold)
    error = _fails_fast(lambda: read_outcome(directory, LAUNCH, OK), fold)
    assert isinstance(error, RunFailed)


def test_read_outcome_refuses_a_socket_in_the_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket

    directory = _prepare(tmp_path)
    _run(directory)
    out = out_dir(directory, LAUNCH)
    with socket.socket(socket.AF_UNIX) as sock:
        monkeypatch.chdir(out / "artifact")  # a short relative name: AF_UNIX paths are short
        sock.bind("s")
        with pytest.raises(RunFailed, match="not a regular file"):
            read_outcome(directory, LAUNCH, OK)


def test_read_outcome_refuses_an_artifact_over_the_byte_budget(tmp_path: Path) -> None:
    directory = _prepare(tmp_path)
    _run(directory)
    (out_dir(directory, LAUNCH) / "artifact" / "big.bin").write_bytes(b"x" * 4096)
    with pytest.raises(RunFailed, match="artifact is too large") as raised:
        read_outcome(directory, LAUNCH, OK, max_artifact_bytes=1024)
    assert raised.value.category == "output"


def test_read_outcome_refuses_an_artifact_over_the_file_budget(tmp_path: Path) -> None:
    directory = _prepare(tmp_path)
    _run(directory)
    artifact = out_dir(directory, LAUNCH) / "artifact"
    for index in range(10):
        (artifact / f"f{index}").write_text("x")
    with pytest.raises(RunFailed, match="too many files"):
        read_outcome(directory, LAUNCH, OK, max_artifact_files=5)


def test_read_outcome_accepts_an_artifact_within_budget(tmp_path: Path) -> None:
    directory = _prepare(tmp_path)
    _run(directory)
    outcome = read_outcome(directory, LAUNCH, OK, max_artifact_bytes=1 << 20, max_artifact_files=50)
    assert outcome.artifact is not None


def test_artifact_budgets_come_from_the_environment() -> None:
    assert max_artifact_bytes({"PEYTO_RUN_MAX_ARTIFACT_MB": "3"}) == 3 << 20
    assert max_artifact_files({"PEYTO_RUN_MAX_ARTIFACT_FILES": "7"}) == 7
    assert max_output_entries({"PEYTO_RUN_MAX_OUTPUT_ENTRIES": "9"}) == 9
    assert max_artifact_bytes({}) > 0 and max_artifact_files({}) > 0


def test_read_outcome_refuses_a_flood_of_entries_outside_the_artifact(tmp_path: Path) -> None:
    directory = _prepare(tmp_path)
    _run(directory)
    junk = out_dir(directory, LAUNCH) / "junk"
    junk.mkdir()
    for index in range(30):
        (junk / f"d{index}").mkdir()
        (junk / f"f{index}").write_text("")
    with pytest.raises(RunFailed, match="too many entries") as raised:
        read_outcome(directory, LAUNCH, OK, max_entries=40)
    assert raised.value.category == "output"


def test_read_outcome_refuses_deeply_nested_output(tmp_path: Path) -> None:
    directory = _prepare(tmp_path)
    _run(directory)
    deep = out_dir(directory, LAUNCH) / "junk"
    for _ in range(20):
        deep = deep / "d"
    deep.mkdir(parents=True)
    with pytest.raises(RunFailed, match="nested too deeply"):
        read_outcome(directory, LAUNCH, OK)


def test_read_outcome_reports_an_unreadable_directory_as_invalid_output(tmp_path: Path) -> None:
    directory = _prepare(tmp_path)
    _run(directory)
    locked = out_dir(directory, LAUNCH) / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        if os.access(locked, os.R_OK):
            pytest.skip("permissions are not enforced (running as root)")
        with pytest.raises(RunFailed, match="cannot be inspected") as raised:
            read_outcome(directory, LAUNCH, OK)
        assert raised.value.category == "output"
    finally:
        locked.chmod(0o700)


def test_read_outcome_reports_an_out_that_is_a_file_as_invalid_output(tmp_path: Path) -> None:
    directory = _prepare(tmp_path)
    out = out_dir(directory, LAUNCH)
    for child in sorted(out.rglob("*"), reverse=True):
        child.rmdir() if child.is_dir() else child.unlink()
    out.rmdir()
    out.write_text("not a directory")
    with pytest.raises(RunFailed, match="cannot be inspected"):
        read_outcome(directory, LAUNCH, OK)
