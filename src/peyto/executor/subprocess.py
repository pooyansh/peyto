"""The subprocess executor: the file contract in a child process.

It exercises the same run directory and runner as a container would, without an image, and
the child keeps running if the worker goes away (``detachable``).
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

from peyto.executor.port import (
    ImageRef,
    ImageUnavailable,
    PreparedRun,
    RunHandle,
    RunOutcome,
    RunStatus,
)
from peyto.executor.rundir import launch_dir, out_dir, read_outcome

__all__ = ["SubprocessExecutor"]

DEFAULT_COMMAND = (sys.executable, "-m", "peyto.runner.main")
KILL_GRACE_SECONDS = 30.0
_SIGNAL_EXIT_BASE = 128


def child_env() -> dict[str, str]:
    """The child's whole environment: ``PATH``, ``HOME=/tmp`` and unbuffered output.

    No DSN, no secret and nothing else of the worker's environment reaches a model.
    """
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": "/tmp",
        "PYTHONUNBUFFERED": "1",
    }


class SubprocessExecutor:
    """Starts ``<command> run --dir D --launch ID`` in a new session and watches it."""

    kind: ClassVar[str] = "subprocess"
    detachable: ClassVar[bool] = False  # the child shares its worker's fate across deploys
    file_based: ClassVar[bool] = True

    def __init__(
        self,
        command: Sequence[str] = DEFAULT_COMMAND,
        *,
        kill_grace_seconds: float = KILL_GRACE_SECONDS,
    ) -> None:
        self._command = tuple(command)
        self._grace = kill_grace_seconds
        self._procs: dict[tuple[str, str], subprocess.Popen[bytes]] = {}
        self._handles: dict[tuple[str, str], RunHandle] = {}

    def start(self, run: PreparedRun) -> RunHandle:
        """Launch the runner; returns at once."""
        request = run.request
        launch = launch_dir(run.run_dir, run.launch_id)
        launch.mkdir(parents=True, exist_ok=True)
        argv = [*self._command, "run", "--dir", str(run.run_dir), "--launch", run.launch_id]
        with (launch / "stderr.log").open("wb") as stderr:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=stderr,
                env=child_env(),
                cwd=str(run.run_dir),
                start_new_session=True,
                close_fds=True,
            )
        handle = RunHandle(
            kind=self.kind,
            role=request.role,
            run_key=request.run_key,
            launch_id=run.launch_id,
            ref=str(proc.pid),
            run_dir=str(run.run_dir),
            image=None,
            started_at=datetime.now(UTC),
            queue=run.queue,
        )
        key = (handle.run_key, handle.launch_id)
        self._procs[key] = proc
        self._handles[key] = handle
        return handle

    def status(self, handle: RunHandle) -> RunStatus:
        """Running while the child lives; exited with the code the runner left behind."""
        proc = self._procs.get((handle.run_key, handle.launch_id))
        if proc is not None:
            code = proc.poll()
            if code is None:
                return RunStatus("running")
            return RunStatus("exited", exit_code=code if code >= 0 else _SIGNAL_EXIT_BASE - code)
        recorded = out_dir(Path(handle.run_dir), handle.launch_id) / "exit_code"
        if recorded.exists():
            return RunStatus("exited", exit_code=int(recorded.read_text("utf-8")))
        return RunStatus("running") if _alive(int(handle.ref)) else RunStatus("gone")

    def result(self, handle: RunHandle) -> RunOutcome:
        """Read and validate the launch's output files."""
        return read_outcome(Path(handle.run_dir), handle.launch_id, self.status(handle))

    def kill(self, handle: RunHandle, reason: str) -> None:
        """SIGTERM the child's process group, then SIGKILL it after a grace period."""
        pid = int(handle.ref)
        _signal_group(pid, signal.SIGTERM)
        timer = threading.Timer(self._grace, _signal_group, args=(pid, signal.SIGKILL))
        timer.daemon = True
        timer.start()

    def cleanup(self, handle: RunHandle) -> None:
        """Forget the child and delete the launch directory."""
        key = (handle.run_key, handle.launch_id)
        proc = self._procs.pop(key, None)
        if proc is not None:
            proc.poll()
        self._handles.pop(key, None)
        shutil.rmtree(launch_dir(Path(handle.run_dir), handle.launch_id), ignore_errors=True)

    def attach(self, data: Mapping[str, Any]) -> RunHandle:
        """Rebuild a handle; the child is found again by its pid or its ``exit_code`` file."""
        return RunHandle.from_json(data)

    def check_image(self, image: ImageRef) -> None:
        """Always refuses: a child process runs in the worker's own environment."""
        raise ImageUnavailable(
            f"needs model image {image}; this worker has no container executor (PEYTO_EXECUTOR)"
        )

    def list_runs(self) -> list[RunHandle]:
        """The runs this process started and has not cleaned up."""
        return list(self._handles.values())


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _signal_group(pid: int, sig: signal.Signals) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, sig)
