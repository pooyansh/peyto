"""``peyto-model-runner``: run one model operation from a run directory.

Commands:

- ``run --dir D --launch ID`` reads ``D/in`` and writes ``D/launches/ID/out``; ``result.json``
  is written last, once, and the exit code says why a run has none (see ``ExitCode``);
- ``describe [--plugin NAME]`` prints what a catalog row needs to know about a plugin;
- ``conformance [--plugin NAME]`` prints the conformance report and exits 5 when it fails.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import FrameType
from typing import Any, TextIO

import pyarrow as pa

from peyto.contracts import ArtifactManifest, Forecaster, output_schema
from peyto.plugins.discovery import PluginError, discover_plugins
from peyto.registry.port import FetchedArtifact
from peyto.runner import ops
from peyto.runner.contract import (
    ContractError,
    ErrorInfo,
    ExitCode,
    RunRequest,
    RunResult,
    write_json_atomic,
)
from peyto.runner.ops import OpError, RunOutcome, Workspace
from peyto.runner.tables import read_table, read_tables, write_table

__all__ = ["main", "run_dir"]

BUILTIN_PLUGINS = frozenset({"seasonal_naive", "ar_recursive"})
MAX_LOG_BYTES = 1 << 20
FOLDS_DIR = "folds"
CATEGORY_EXIT = {
    "plugin": ExitCode.PLUGIN,
    "input": ExitCode.INPUT,
    "model": ExitCode.MODEL,
    "output": ExitCode.OUTPUT,
}


class _RunnerLog:
    """``runner.log``: progress lines, capped; never environment or request values."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._written = 0
        self._lock = threading.Lock()

    def line(self, text: str) -> None:
        stamped = f"{time.strftime('%H:%M:%S')} {text}\n"
        with self._lock:
            if self._written + len(stamped) > MAX_LOG_BYTES:
                return
            self._written += len(stamped)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(stamped)


class _Finish:
    """The single place that writes ``result.json`` and ``exit_code``, once.

    The wall-time timer, the SIGTERM handler and the normal path all end here; whoever comes
    second does nothing, so a result is never half one outcome and half another.
    """

    def __init__(self, out_dir: Path, exit_fn: Callable[[int], object], log: _RunnerLog) -> None:
        self._out = out_dir
        self._exit = exit_fn
        self._log = log
        self._lock = threading.Lock()
        self._code: int | None = None

    @property
    def code(self) -> int | None:
        """The exit code of the winning caller, or ``None`` while nothing has finished."""
        return self._code

    def complete(self, result: RunResult, code: int) -> bool:
        """Write the result and exit with ``code``; False if another caller got there first."""
        with self._lock:
            if self._code is not None:
                return False
            self._code = code
            write_json_atomic(self._out / "result.json", result.to_json())
            (self._out / "exit_code").write_text(str(code), encoding="utf-8")
            self._log.line(f"finished status={result.status} exit={code}")
            sys.stdout.flush()
            sys.stderr.flush()
            self._exit(code)
        return True


def _error_result(
    request: RunRequest | None, raw: Mapping[str, Any], category: str, exc: BaseException
) -> RunResult:
    op: Any = request.op if request else raw.get("op", "fit")
    role: Any = request.role if request else raw.get("role", "train")
    return RunResult(
        op=op,
        role=role,
        status="error",
        plugin=_plugin_of(request),
        error=ErrorInfo(category, type(exc).__name__, str(exc)),
    )


def _plugin_of(request: RunRequest | None) -> dict[str, str]:
    if request is None:
        return {}
    return {"name": request.plugin, "version": request.plugin_version}


def _read_request(run: Path) -> tuple[RunRequest | None, Mapping[str, Any], ContractError | None]:
    raw: Mapping[str, Any] = {}
    try:
        raw = json.loads((run / "in" / "request.json").read_text("utf-8"))
        return RunRequest.from_json(raw), raw, None
    except (OSError, json.JSONDecodeError) as exc:
        return None, raw, ContractError(f"cannot read request.json: {type(exc).__name__}")
    except ContractError as exc:
        return None, raw, exc


def _load_artifact(run: Path, request: RunRequest) -> FetchedArtifact | None:
    manifest_path = run / "in" / "artifact_manifest.json"
    if not manifest_path.exists():
        return None
    manifest = ArtifactManifest.from_json(json.loads(manifest_path.read_text("utf-8")))
    return FetchedArtifact(run / "in" / "artifact", manifest, request.artifact_id or "")


def _reuse_folds(
    run: Path, request: RunRequest, keys: Sequence[str], out_folds: Path
) -> frozenset[str]:
    """Link or copy finished fold files of earlier launches whose fingerprint and schema match.

    A relative ``reuse`` entry is relative to the run directory, which is how a container sees
    it (the worker's own paths do not exist there).
    """
    expected = output_schema(request.quantiles)
    reused: set[str] = set()
    for source in request.reuse:
        for key in keys:
            candidate = run / source / f"{key}.arrow"
            if key in reused or candidate.is_symlink() or not candidate.is_file():
                continue
            try:
                if not read_table(candidate).schema.equals(expected):
                    continue
            except ContractError:
                continue
            _link_or_copy(candidate, out_folds / f"{key}.arrow")
            reused.add(key)
    return frozenset(reused)


def _link_or_copy(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def _write_fold(out_folds: Path) -> Callable[[str, pa.Table], None]:
    def write(key: str, table: pa.Table) -> None:
        tmp = out_folds / f".{key}.tmp"
        write_table(tmp, table)
        os.replace(tmp, out_folds / f"{key}.arrow")

    return write


def _write_outputs(out: Path, request: RunRequest, outcome: RunOutcome) -> dict[str, Any]:
    """Write the files of ``outcome`` besides the folds; return the ``outputs`` document."""
    outputs: dict[str, Any] = {}
    if outcome.artifact is not None:
        write_json_atomic(out / "artifact_manifest.json", outcome.artifact.to_json())
        outputs["artifact"] = ops.ARTIFACT_DIR
    if outcome.forecast is not None:
        write_table(out / "forecast.arrow", outcome.forecast.table)
        outputs["forecast"] = "forecast.arrow"
    if request.op == "folds":
        outputs["folds"] = list(outcome.fold_order)
    return outputs


def _execute(
    run: Path,
    out: Path,
    request: RunRequest,
    plugins: Mapping[str, type[Forecaster]],
    log: _RunnerLog,
) -> RunOutcome:
    tables = read_tables(run / "in")
    ws = Workspace(
        request=request,
        history=tables.history,
        future=tables.future,
        static=tables.static,
        artifact=_load_artifact(run, request),
        out_dir=out,
    )
    skip: frozenset[str] = frozenset()
    on_fold = None
    if request.op == "folds":
        out_folds = out / FOLDS_DIR
        out_folds.mkdir(exist_ok=True)
        skip = _reuse_folds(run, request, ops.fold_fingerprints(ws), out_folds)
        on_fold = _write_fold(out_folds)
        log.line(f"folds total={len(request.folds)} reused={len(skip)}")
    return ops.execute(ws, plugins=plugins, skip=skip, on_fold=on_fold)


def _ok_result(
    request: RunRequest, outcome: RunOutcome, outputs: dict[str, Any], t0: float
) -> RunResult:
    done = tuple(k for k in outcome.fold_order if k not in outcome.folds_reused)
    return RunResult(
        op=request.op,
        role=request.role,
        status="ok",
        plugin=_plugin_of(request),
        outputs=outputs,
        artifact_manifest=None if outcome.artifact is None else outcome.artifact.to_json(),
        folds_done=done,
        folds_reused=outcome.folds_reused,
        environment=ops.environment(requirements=outcome.requirements),
        elapsed_seconds=round(time.monotonic() - t0, 3),
    )


def _install_guards(
    request: RunRequest, finish: _Finish
) -> tuple[threading.Timer | None, Callable[[], None]]:
    """Arm the wall-time timer and the SIGTERM handler; return the timer and an undo function."""

    def timed_out() -> None:
        finish.complete(
            _error_result(
                request,
                {},
                "timeout",
                TimeoutError(f"timed out after {request.wall_seconds} s"),
            ),
            ExitCode.TIMEOUT,
        )

    def terminated(signum: int, frame: FrameType | None) -> None:
        finish.complete(
            _error_result(request, {}, "terminated", RuntimeError("terminated by SIGTERM")),
            ExitCode.TERMINATED,
        )

    timer: threading.Timer | None = None
    if request.wall_seconds:
        timer = threading.Timer(request.wall_seconds, timed_out)
        timer.daemon = True
        timer.start()
    previous: Any = None
    armed = False
    try:
        previous = signal.signal(signal.SIGTERM, terminated)
        armed = True
    except ValueError:  # not the main thread (tests): no handler
        pass

    def undo() -> None:
        if timer is not None:
            timer.cancel()
        if armed:
            signal.signal(signal.SIGTERM, previous)

    return timer, undo


def run_dir(
    directory: Path,
    launch_id: str,
    *,
    plugins: Mapping[str, type[Forecaster]] | None = None,
    exit_fn: Callable[[int], object] = os._exit,
) -> int:
    """Run the request in ``directory/in`` and write ``directory/launches/<launch_id>/out``.

    Args:
        directory: The run directory.
        launch_id: This launch's id; its ``out`` directory is created here.
        plugins: Installed plugins; defaults to entry-point discovery.
        exit_fn: Ends the process with the exit code; ``os._exit`` unless tests replace it.

    Returns:
        The exit code (reached only when ``exit_fn`` returns).
    """
    out = directory / "launches" / launch_id / "out"
    out.mkdir(parents=True, exist_ok=True)
    log = _RunnerLog(out / "runner.log")
    finish = _Finish(out, exit_fn, log)
    request, raw, bad = _read_request(directory)
    if request is None:
        assert bad is not None
        finish.complete(_error_result(None, raw, "bad_request", bad), ExitCode.BAD_REQUEST)
        return finish.code or ExitCode.BAD_REQUEST
    log.line(f"start op={request.op} role={request.role} plugin={request.plugin}")
    t0 = time.monotonic()
    _, undo = _install_guards(request, finish)
    try:
        installed = plugins if plugins is not None else discover_plugins()
        outcome = _execute(directory, out, request, installed, log)
        outputs = _write_outputs(out, request, outcome)
        finish.complete(_ok_result(request, outcome, outputs, t0), ExitCode.OK)
    except OpError as err:
        log.line(f"error category={err.category} type={type(err.exc).__name__}")
        finish.complete(
            _error_result(request, {}, err.category, err.exc), CATEGORY_EXIT[err.category]
        )
    except (ContractError, PluginError) as exc:
        category = "plugin" if isinstance(exc, PluginError) else "bad_request"
        code = ExitCode.PLUGIN if category == "plugin" else ExitCode.BAD_REQUEST
        finish.complete(_error_result(request, {}, category, exc), code)
    except Exception as exc:
        log.line(f"error category=model type={type(exc).__name__}")
        finish.complete(_error_result(request, {}, "model", exc), ExitCode.MODEL)
    finally:
        undo()
    return finish.code if finish.code is not None else ExitCode.MODEL


def _pick_plugin(name: str | None, plugins: Mapping[str, type[Forecaster]]) -> type[Forecaster]:
    if name is not None:
        if name not in plugins:
            raise LookupError(f"plugin {name!r} is not installed")
        return plugins[name]
    external = sorted(n for n in plugins if n not in BUILTIN_PLUGINS)
    if len(external) == 1:
        return plugins[external[0]]
    where = f"installed: {', '.join(external)}" if external else "only built-in plugins"
    raise LookupError(f"pass --plugin NAME ({where})")


def _print_json(data: Any, stream: TextIO) -> None:
    stream.write(json.dumps(data, sort_keys=True) + "\n")
    stream.flush()


def _inspect(command: str, name: str | None) -> int:
    try:
        plugins = discover_plugins()
        cls = _pick_plugin(name, plugins)
    except (LookupError, PluginError) as exc:
        print(f"peyto-model-runner {command}: {exc}", file=sys.stderr)
        return ExitCode.BAD_REQUEST
    if command == "describe":
        _print_json(ops.describe(cls.name, plugins), sys.stdout)
        return ExitCode.OK
    report = ops.conformance(cls)
    _print_json(report, sys.stdout)
    return ExitCode.OK if report["ok"] else ExitCode.MODEL


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="peyto-model-runner", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run the request of a run directory")
    run.add_argument("--dir", required=True, type=Path)
    run.add_argument("--launch", required=True)
    for name in ("describe", "conformance"):
        inspect = commands.add_parser(name, help=f"print the plugin's {name}")
        inspect.add_argument("--plugin", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; the exit code for the ``inspect`` commands, and for ``run`` when it returns."""
    args = _parser().parse_args(argv)
    if args.command == "run":
        return run_dir(args.dir, args.launch)
    return _inspect(args.command, args.plugin)


if __name__ == "__main__":
    sys.exit(main())
