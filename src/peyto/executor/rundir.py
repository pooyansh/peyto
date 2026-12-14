"""The run directory: layout, writing inputs, and reading back outputs without trusting them.

::

    <runs>/<run_key>/in/                       request.json, Arrow tables, an optional artifact
    <runs>/<run_key>/launches/<id>/out/        result.json, exit_code, artifact/, forecast.arrow,
                                               folds/<fold fingerprint>.arrow, runner.log
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa

from peyto.contracts import ArtifactManifest, ForecastOutput
from peyto.executor.port import (
    ExecutorUnavailable,
    ImageRef,
    InvalidRunHandle,
    RunFailed,
    RunOutcome,
    RunStatus,
    check_run_ids,
)
from peyto.registry.port import FetchedArtifact
from peyto.runner.contract import (
    ContractError,
    RunRequest,
    RunResult,
    write_json_atomic,
)
from peyto.runner.ops import ARTIFACT_DIR
from peyto.runner.tables import input_fingerprint, open_regular, read_table, write_tables

__all__ = [
    "DEFAULT_MAX_OUTPUT_MB",
    "OOM_EXIT_CODE",
    "StagedInputs",
    "launch_dir",
    "materialize",
    "max_artifact_bytes",
    "max_artifact_files",
    "max_output_bytes",
    "max_output_entries",
    "new_launch_id",
    "out_dir",
    "read_outcome",
    "remove_launch_dir",
    "reuse_launch_ids",
    "run_dir_for",
    "runs_root_for",
    "stage_inputs",
]

DEFAULT_MAX_OUTPUT_MB = 512
DEFAULT_MAX_ARTIFACT_MB = 4096
DEFAULT_MAX_ARTIFACT_FILES = 10_000
DEFAULT_MAX_OUTPUT_ENTRIES = 20_000
MAX_OUTPUT_DEPTH = 16
OOM_EXIT_CODE = 137
SIGTERM_EXIT_CODE = 143
MAX_RESULT_BYTES = 1 << 20
_BYTES_PER_MB = 1 << 20
_LAUNCH_ID = re.compile(r"^[0-9a-f]{16}$")
_FOLD_KEY = re.compile(r"^[0-9a-f]{64}$")
_MAX_OUTPUT_ENV = "PEYTO_RUN_MAX_OUTPUT_MB"
_MAX_ARTIFACT_ENV = "PEYTO_RUN_MAX_ARTIFACT_MB"
_MAX_ARTIFACT_FILES_ENV = "PEYTO_RUN_MAX_ARTIFACT_FILES"
_MAX_ENTRIES_ENV = "PEYTO_RUN_MAX_OUTPUT_ENTRIES"


def max_output_bytes(env: dict[str, str] | None = None) -> int:
    """The cap on forecast and fold files, from ``PEYTO_RUN_MAX_OUTPUT_MB`` (default 512)."""
    source = os.environ if env is None else env
    return int(source.get(_MAX_OUTPUT_ENV) or DEFAULT_MAX_OUTPUT_MB) * _BYTES_PER_MB


def max_artifact_bytes(env: dict[str, str] | None = None) -> int:
    """The cap on ``out/artifact/`` bytes, from ``PEYTO_RUN_MAX_ARTIFACT_MB`` (default 4096)."""
    source = os.environ if env is None else env
    return int(source.get(_MAX_ARTIFACT_ENV) or DEFAULT_MAX_ARTIFACT_MB) * _BYTES_PER_MB


def max_artifact_files(env: dict[str, str] | None = None) -> int:
    """The cap on the files of ``out/artifact/``, from ``PEYTO_RUN_MAX_ARTIFACT_FILES``."""
    source = os.environ if env is None else env
    return int(source.get(_MAX_ARTIFACT_FILES_ENV) or DEFAULT_MAX_ARTIFACT_FILES)


_default_artifact_bytes = max_artifact_bytes  # read_outcome's parameters shadow the names
_default_artifact_files = max_artifact_files


def max_output_entries(env: dict[str, str] | None = None) -> int:
    """The cap on files plus directories under ``out/``, from ``PEYTO_RUN_MAX_OUTPUT_ENTRIES``."""
    source = os.environ if env is None else env
    return int(source.get(_MAX_ENTRIES_ENV) or DEFAULT_MAX_OUTPUT_ENTRIES)


def new_launch_id() -> str:
    """A fresh launch id: 16 hex characters."""
    return secrets.token_hex(8)


def runs_root_for(executor: object, runs_root: Path, image: ImageRef | None) -> Path:
    """The directory that holds the run directories of ``image`` on ``executor``.

    Most executors keep every run directly under ``runs_root``. One whose runs are isolated per
    image (ECS: an EFS access point per digest) names a subdirectory with ``image_subdir``.
    """
    subdir = getattr(executor, "image_subdir", None)
    if image is None or subdir is None:
        return runs_root
    return runs_root / str(subdir(image))


def run_dir_for(runs_root: Path, run_key: str) -> Path:
    """``<runs>/<run_key>``."""
    return runs_root / run_key


def launch_dir(run_dir: Path, launch_id: str) -> Path:
    """``<run_dir>/launches/<launch_id>``."""
    return run_dir / "launches" / launch_id


def remove_launch_dir(
    run_dir: str | Path, run_key: str, launch_id: str, *, runs_root: Path | None = None
) -> None:
    """Delete ``<run_dir>/launches/<launch_id>`` after checking the handle that names it.

    A handle may come from the database or a container label, so nothing in it is trusted: the
    ids must have the platform's format, ``run_dir`` must be a real directory (not a symlink)
    named after the run key, and the launch directory must resolve inside it. When ``runs_root``
    is known, ``run_dir`` must also resolve inside that.

    Raises:
        InvalidRunHandle: If any check fails; nothing is deleted.
    """
    check_run_ids(run_key, launch_id)
    run = Path(run_dir)
    if run.name != run_key or run.is_symlink():
        raise InvalidRunHandle(f"run directory {run} is not the directory of run {run_key}")
    target = launch_dir(run, launch_id)
    inside_run = target.resolve().is_relative_to(run.resolve())
    inside_root = runs_root is None or run.resolve().is_relative_to(runs_root.resolve())
    if not (inside_run and inside_root):
        raise InvalidRunHandle(f"launch directory {target} is outside the runs directory")
    shutil.rmtree(target, ignore_errors=True)


def out_dir(run_dir: Path, launch_id: str) -> Path:
    """``<run_dir>/launches/<launch_id>/out``: the one directory a launch writes to."""
    return launch_dir(run_dir, launch_id) / "out"


@dataclass(frozen=True)
class StagedInputs:
    """Input tables written to a staging directory, with their fingerprint."""

    root: Path
    fingerprint: str


def stage_inputs(
    runs_root: Path,
    *,
    history: pa.Table,
    future: pa.Table | None = None,
    static: pa.Table | None = None,
    artifact: FetchedArtifact | None = None,
) -> StagedInputs:
    """Write the inputs of a run to a staging directory and fingerprint them.

    The fingerprint is part of the run key, which names the final directory, so the tables
    have to exist before the request can be completed. An artifact is copied, never linked.
    """
    runs_root.mkdir(parents=True, exist_ok=True)
    root = runs_root / f".staging-{uuid.uuid4().hex}"
    inputs = root / "in"
    inputs.mkdir(parents=True)
    try:
        write_tables(inputs, history, future, static)
        if artifact is not None:
            shutil.copytree(
                artifact.path, inputs / "artifact"
            )  # a copy: a run must not touch the registry
            write_json_atomic(inputs / "artifact_manifest.json", artifact.manifest.to_json())
        return StagedInputs(root, input_fingerprint(inputs))
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise


def materialize(staged: StagedInputs, runs_root: Path, request: RunRequest, launch_id: str) -> Path:
    """Complete the run directory: ``in/`` with the request, and an empty ``out/`` for the launch.

    If ``<run_key>/in`` already exists (an earlier launch of the same run), its tables are
    kept and the staged copy is dropped; the request is rewritten atomically.

    Returns:
        The run directory.
    """
    run = run_dir_for(runs_root, request.run_key)
    run.mkdir(parents=True, exist_ok=True)
    final_in = run / "in"
    if final_in.exists():
        shutil.rmtree(staged.root, ignore_errors=True)
    else:
        os.replace(staged.root / "in", final_in)
        shutil.rmtree(staged.root, ignore_errors=True)
    write_json_atomic(final_in / "request.json", request.to_json())
    out_dir(run, launch_id).mkdir(parents=True, exist_ok=True)
    return run


def reuse_launch_ids(reuse: tuple[str, ...]) -> tuple[str, ...]:
    """Launch ids named by a request's relative ``launches/<id>/out/folds`` reuse entries."""
    found: list[str] = []
    for entry in reuse:
        parts = Path(entry).parts
        if (
            len(parts) >= 3
            and parts[0] == "launches"
            and parts[2] == "out"
            and _LAUNCH_ID.match(parts[1])
        ):
            found.append(parts[1])
    return tuple(found)


def _invalid(message: str) -> RunFailed:
    return RunFailed(f"model output invalid: {message}", category="output")


@dataclass
class _ArtifactBudget:
    """What is left of the byte and file allowance of ``out/artifact/`` during the walk."""

    bytes_left: int
    files_left: int
    entries_left: int

    def entry(self, name: Path) -> None:
        """Count one file or directory anywhere under ``out/``."""
        self.entries_left -= 1
        if self.entries_left < 0:
            raise _invalid(f"too many entries in output (stopped at {name})")

    def take(self, size: int) -> None:
        self.bytes_left -= size
        self.files_left -= 1
        if self.files_left < 0:
            raise RunFailed("model output invalid: artifact has too many files", category="output")
        if self.bytes_left < 0:
            raise RunFailed("model output invalid: artifact is too large", category="output")


def _refuse_unsafe_files(out: Path, budget: _ArtifactBudget) -> None:
    try:
        _walk_output(out, budget)
    except OSError as exc:  # unreadable directory, ``out`` that is not a directory, ...
        raise _invalid(f"output cannot be inspected: {exc.strerror or exc}") from exc


def _walk_output(out: Path, budget: _ArtifactBudget) -> None:
    """Reject anything under ``out`` that is not a regular file or a directory.

    A symlink could point at host files; a FIFO, socket or device could block a reader forever.
    The walk uses ``lstat`` so nothing is followed or opened. Every entry counts against the
    entry budget, files of ``out/artifact/`` against the byte and file budgets, and the depth is
    capped; the walk stops as soon as one is spent.
    """
    try:
        top = os.lstat(out)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(top.st_mode):
        raise _invalid("out directory is a symlink")
    artifact = out / ARTIFACT_DIR
    pending = [(out, 0)]
    while pending:
        directory, depth = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                info = entry.stat(follow_symlinks=False)
                path = Path(entry.path)
                name = path.relative_to(out)
                budget.entry(name)
                if stat.S_ISDIR(info.st_mode):
                    if depth + 1 > MAX_OUTPUT_DEPTH:
                        raise _invalid(f"{name} in output is nested too deeply")
                    pending.append((path, depth + 1))
                elif stat.S_ISLNK(info.st_mode):
                    raise _invalid(f"symlink {name} in output")
                elif not stat.S_ISREG(info.st_mode):
                    raise _invalid(f"{name} in output is not a regular file")
                elif path.is_relative_to(artifact):
                    budget.take(info.st_size)


def _missing_result(status: RunStatus) -> Exception:
    code = status.exit_code
    if status.oom or code == OOM_EXIT_CODE:
        return RunFailed("killed: out of memory", category="oom")
    if code == SIGTERM_EXIT_CODE:
        return ExecutorUnavailable("the run was terminated before it wrote a result")
    return RunFailed(f"runner exited with code {code} and wrote no result", category="runner")


_ERROR_PREFIX = {
    "bad_request": "runner contract mismatch: ",
    "plugin": "plugin not available in the model environment: ",
    "output": "model output invalid: ",
}


def _failure(result: RunResult) -> Exception:
    error = result.error
    if error is None:
        return _invalid("an error result without an error")
    if error.category == "terminated":
        return ExecutorUnavailable("the run was terminated")
    if error.category == "timeout":
        return RunFailed(error.message, category="timeout")
    prefix = _ERROR_PREFIX.get(error.category)
    text = f"{prefix}{error.message}" if prefix else f"{error.type}: {error.message}"
    return RunFailed(text, category=error.category)


def _read_result(out: Path, status: RunStatus) -> RunResult:
    path = out / "result.json"
    if not path.exists():
        raise _missing_result(status)
    try:
        fd = open_regular(path)
    except ContractError as exc:
        raise _invalid(str(exc)) from exc
    with os.fdopen(fd, "rb") as handle:
        raw = handle.read(MAX_RESULT_BYTES + 1)
    if len(raw) > MAX_RESULT_BYTES:
        raise _invalid("result.json is too large")
    try:
        return RunResult.from_json(json.loads(raw.decode("utf-8")))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise _invalid("result.json is not valid JSON") from exc
    except ContractError as exc:
        raise RunFailed(f"runner contract mismatch: {exc}", category="bad_request") from exc


def _quantiles_of(table: pa.Table) -> tuple[float, ...]:
    """The quantiles a forecast table carries: its ``qNN`` columns after ``mean``, in order."""
    names = table.column_names[5:]
    if table.column_names[4:5] != ["mean"] or not all(re.fullmatch(r"q\d{2}", n) for n in names):
        raise ValueError("not a forecast table")
    return tuple(int(n[1:]) / 100 for n in names)


def _forecast_table(path: Path) -> tuple[pa.Table, tuple[float, ...]]:
    """Read a forecast file and check its schema; the plugin chose the quantile order."""
    try:
        table = read_table(path)
        quantiles = _quantiles_of(table)
        ForecastOutput(table, quantiles)
    except (ContractError, ValueError) as exc:
        raise _invalid(f"{path.name}: {exc}") from exc
    return table, quantiles


def _artifact(out: Path, result: RunResult) -> tuple[Path, ArtifactManifest]:
    if result.artifact_manifest is None:
        raise _invalid("the result names no artifact")
    try:
        manifest = ArtifactManifest.from_json(result.artifact_manifest)
    except (KeyError, TypeError) as exc:
        raise _invalid(f"artifact manifest: {exc!r}") from exc
    directory = out / ARTIFACT_DIR
    if not directory.is_dir():
        raise _invalid("the artifact directory is missing")
    root = directory.resolve()
    for name in manifest.files.values():
        target = (directory / name).resolve()
        if not target.is_relative_to(root) or not target.exists():
            raise _invalid(f"artifact file {name!r} is missing or outside the artifact")
    return directory, manifest


def _requirements(result: RunResult) -> tuple[str, ...] | None:
    recorded = result.environment.get("requirements")
    return None if recorded is None else tuple(str(r) for r in recorded)


def _python(result: RunResult) -> str | None:
    recorded = result.environment.get("python")
    return None if recorded is None else str(recorded)


def _fold_tables(
    out: Path, request: RunRequest, result: RunResult, budget: list[int]
) -> tuple[dict[str, pa.Table], tuple[str, ...]]:
    keys = result.outputs.get("folds")
    if not isinstance(keys, list) or len(keys) != len(request.folds):
        raise _invalid(f"expected {len(request.folds)} folds in the result")
    tables: dict[str, pa.Table] = {}
    for key in keys:
        if not isinstance(key, str) or not _FOLD_KEY.match(key):
            raise _invalid(f"bad fold key {key!r}")
        path = out / "folds" / f"{key}.arrow"
        budget[0] -= path.stat().st_size if path.exists() else 0
        if budget[0] < 0:
            raise RunFailed("model output too large", category="output")
        tables[key] = _forecast_table(path)[0]
    return tables, tuple(keys)


def read_outcome(
    run_dir: Path,
    launch_id: str,
    status: RunStatus,
    *,
    max_bytes: int | None = None,
    max_artifact_bytes: int | None = None,
    max_artifact_files: int | None = None,
    max_entries: int | None = None,
) -> RunOutcome:
    """Read and re-validate what a launch wrote; trust nothing in it.

    ``result.json`` is the source of truth; the exit code only explains a missing result.
    Forecasts are checked against the request's quantiles, folds against the request's fold
    count, the artifact against its manifest. Symlinks, special files and outputs over the byte or
    file budgets (``max_bytes`` for forecasts and folds; the artifact has its own) are refused.

    Raises:
        RunFailed: If the run failed or its output is invalid.
        ExecutorUnavailable: If it ended for a transient reason (terminated without a result).
    """
    out = out_dir(run_dir, launch_id)
    _refuse_unsafe_files(
        out,
        _ArtifactBudget(
            _default_artifact_bytes() if max_artifact_bytes is None else max_artifact_bytes,
            _default_artifact_files() if max_artifact_files is None else max_artifact_files,
            max_output_entries() if max_entries is None else max_entries,
        ),
    )
    result = _read_result(out, status)
    if result.status != "ok":
        raise _failure(result)
    request = RunRequest.from_json(json.loads((run_dir / "in" / "request.json").read_text("utf-8")))
    budget = [max_output_bytes() if max_bytes is None else max_bytes]
    if request.op in ("fit", "fit_incremental"):
        directory, manifest = _artifact(out, result)
        return RunOutcome(
            artifact_dir=directory,
            artifact=manifest,
            requirements=_requirements(result),
            python=_python(result),
        )
    if request.op == "predict":
        path = out / "forecast.arrow"
        budget[0] -= path.stat().st_size if path.exists() else 0
        if budget[0] < 0:
            raise RunFailed("model output too large", category="output")
        table, quantiles = _forecast_table(path)
        return RunOutcome(forecast=ForecastOutput(table, quantiles))
    tables, order = _fold_tables(out, request, result, budget)
    return RunOutcome(folds=tables, fold_order=order, folds_reused=result.folds_reused)
