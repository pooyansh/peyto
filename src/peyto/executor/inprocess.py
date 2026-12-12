"""The in-process executor: the model run happens in the worker's own process, synchronously."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, ClassVar

from peyto.executor.port import (
    ImageRef,
    ImageUnavailable,
    PreparedRun,
    RunHandle,
    RunOutcome,
    RunStatus,
)
from peyto.plugins.discovery import discover_plugins
from peyto.runner.ops import OpError, execute

__all__ = ["InProcessExecutor"]


class InProcessExecutor:
    """Runs ``ops.execute`` inside ``start``; the handle it returns is already exited.

    Nothing is written to disk and the run cannot be killed mid-fit. Errors surface from
    ``start`` as the plugin's own exception, exactly as a direct call would raise it.
    """

    kind: ClassVar[str] = "inprocess"
    detachable: ClassVar[bool] = False
    file_based: ClassVar[bool] = False

    def __init__(self) -> None:
        self._outcomes: dict[tuple[str, str], RunOutcome] = {}

    def start(self, run: PreparedRun) -> RunHandle:
        """Run to completion and keep the outcome for :meth:`result`.

        Raises:
            ValueError: If ``run`` carries no in-memory workspace.
            Exception: Whatever the plugin (or the lease check between folds) raised.
        """
        if run.workspace is None:
            raise ValueError("the in-process executor needs an in-memory workspace")
        plugins = run.plugins if run.plugins is not None else discover_plugins()
        try:
            outcome = execute(
                run.workspace,
                plugins=plugins,
                check=run.check,
                capture_env=False,
                fingerprints=False,
            )
        except OpError as err:
            raise err.exc from None
        request = run.request
        self._outcomes[(request.run_key, run.launch_id)] = outcome
        return RunHandle(
            kind=self.kind,
            role=request.role,
            run_key=request.run_key,
            launch_id=run.launch_id,
            ref="inprocess",
            run_dir=str(run.run_dir),
            image=None,
            started_at=datetime.now(UTC),
            queue=run.queue,
        )

    def status(self, handle: RunHandle) -> RunStatus:
        """Exited with code 0 while the outcome is held, gone after cleanup."""
        if (handle.run_key, handle.launch_id) in self._outcomes:
            return RunStatus("exited", exit_code=0)
        return RunStatus("gone")

    def result(self, handle: RunHandle) -> RunOutcome:
        """The outcome kept by :meth:`start`."""
        return self._outcomes[(handle.run_key, handle.launch_id)]

    def kill(self, handle: RunHandle, reason: str) -> None:
        """Nothing to kill: the run finished before ``start`` returned."""

    def cleanup(self, handle: RunHandle) -> None:
        """Drop the kept outcome."""
        self._outcomes.pop((handle.run_key, handle.launch_id), None)

    def attach(self, data: Mapping[str, Any]) -> RunHandle:
        """Rebuild a handle (its outcome is gone, so its status is ``gone``)."""
        return RunHandle.from_json(data)

    def check_image(self, image: ImageRef) -> None:
        """Always refuses: this executor runs in the worker's own environment."""
        raise ImageUnavailable(
            f"needs model image {image}; this worker has no container executor (PEYTO_EXECUTOR)"
        )

    def list_runs(self) -> list[RunHandle]:
        """No runs outlive the process."""
        return []
