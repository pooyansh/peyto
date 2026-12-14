"""The worker's side of the launcher: an executor that asks ``peyto-launcher`` to run containers.

The worker has no Docker socket. It writes the run directory on the shared runs volume, asks the
launcher to start a container over HTTP and reads the outputs back from the same volume.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

import httpx

from peyto.executor.port import (
    ExecutorUnavailable,
    ImageRef,
    ImageUnavailable,
    PreparedRun,
    RunFailed,
    RunHandle,
    RunOutcome,
    RunStatus,
)
from peyto.executor.rundir import read_outcome, remove_launch_dir, reuse_launch_ids

__all__ = ["LauncherExecutor"]

log = logging.getLogger(__name__)

TIMEOUT_SECONDS = 30.0
# POST /runs may wait for a running sibling to stop (30 s each), and /images/check pulls images
# of several GB: both get a long, configurable timeout (PEYTO_LAUNCHER_START_TIMEOUT_SECONDS).
SLOW_TIMEOUT_SECONDS = 900.0
START_ATTEMPTS = 3  # POST /runs is idempotent by (run_key, launch_id), so a retry is safe
_NOT_FOUND = 404
_FORBIDDEN = 403
_CLIENT_ERRORS = (401, 403, 422)


class LauncherExecutor:
    """Runs model containers through ``peyto-launcher``."""

    kind: ClassVar[str] = "launcher"
    detachable: ClassVar[bool] = True
    file_based: ClassVar[bool] = True

    def __init__(
        self,
        url: str,
        runs_root: Path,
        *,
        token: str | None = None,
        client: httpx.Client | None = None,
        slow_timeout: float = SLOW_TIMEOUT_SECONDS,
    ) -> None:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._http = client or httpx.Client(base_url=url, headers=headers, timeout=TIMEOUT_SECONDS)
        self._runs_root = runs_root
        self._slow = slow_timeout

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> LauncherExecutor:
        """Build from ``PEYTO_LAUNCHER_URL``, ``PEYTO_LAUNCHER_TOKEN`` and ``PEYTO_RUNS_DIR``.

        Raises:
            ValueError: If the URL is not set.
        """
        url = env.get("PEYTO_LAUNCHER_URL")
        if not url:
            raise ValueError("PEYTO_EXECUTOR=launcher needs PEYTO_LAUNCHER_URL")
        runs = Path(env.get("PEYTO_RUNS_DIR") or "/var/lib/peyto/runs")
        slow = float(env.get("PEYTO_LAUNCHER_START_TIMEOUT_SECONDS") or SLOW_TIMEOUT_SECONDS)
        return cls(url, runs, token=env.get("PEYTO_LAUNCHER_TOKEN") or None, slow_timeout=slow)

    def _call(
        self, method: str, path: str, *, slow: bool = False, attempts: int = 1, **kwargs: Any
    ) -> httpx.Response:
        if slow:
            kwargs["timeout"] = self._slow
        for attempt in range(attempts):
            try:
                return self._http.request(method, path, **kwargs)
            except httpx.HTTPError as exc:
                if attempt + 1 == attempts:
                    raise ExecutorUnavailable(
                        f"the launcher is unreachable: {type(exc).__name__}"
                    ) from exc
        raise AssertionError("unreachable")  # attempts >= 1

    def _fail(self, response: httpx.Response, what: str) -> Exception:
        detail = _detail(response)
        if response.status_code in _CLIENT_ERRORS:
            # The launcher said no, and asking again cannot change that: a terminal failure.
            return RunFailed(f"the launcher refused {what}: {detail}", category="launcher")
        return ExecutorUnavailable(f"the launcher failed {what} ({response.status_code}): {detail}")

    def start(self, run: PreparedRun) -> RunHandle:
        """Ask the launcher to start the container; returns at once."""
        if run.image is None:
            raise ImageUnavailable("a container run needs a model image")
        request = run.request
        body = {
            "run_key": request.run_key,
            "launch_id": run.launch_id,
            "image": str(run.image),
            "profile": run.profile.name,
            "job": run.job_id,
            "queue": run.queue,
            "role": request.role,
            "reuse_launches": list(reuse_launch_ids(request.reuse)),
        }
        response = self._call("POST", "/runs", json=body, slow=True, attempts=START_ATTEMPTS)
        if response.status_code == _NOT_FOUND:
            raise ImageUnavailable(_detail(response))
        if response.status_code == _FORBIDDEN:
            raise ImageUnavailable(f"image {run.image} is not allowed: {_detail(response)}")
        if response.status_code != 201:
            raise self._fail(response, "to start the run")
        launched = RunHandle.from_json(response.json())
        return RunHandle(
            kind=self.kind,
            role=launched.role,
            run_key=launched.run_key,
            launch_id=launched.launch_id,
            ref=launched.ref,
            run_dir=str(run.run_dir),
            image=str(run.image),
            started_at=launched.started_at,
            queue=run.queue,
        )

    def status(self, handle: RunHandle) -> RunStatus:
        """What the launcher says: running, exited (code, out of memory) or gone."""
        response = self._call("GET", f"/runs/{handle.run_key}/{handle.launch_id}")
        if response.status_code == _NOT_FOUND:
            return RunStatus("gone")
        if response.status_code != 200:
            raise self._fail(response, "to report the run")
        data = response.json()
        return RunStatus(data["state"], exit_code=data.get("exit_code"), oom=bool(data.get("oom")))

    def result(self, handle: RunHandle) -> RunOutcome:
        """Read and validate the launch's output files from the shared volume."""
        return read_outcome(Path(handle.run_dir), handle.launch_id, self.status(handle))

    def kill(self, handle: RunHandle, reason: str) -> None:
        """Ask for a stop (SIGTERM, a grace period, SIGKILL); the launcher answers at once."""
        response = self._call(
            "POST", f"/runs/{handle.run_key}/{handle.launch_id}/kill", json={"reason": reason[:200]}
        )
        if response.status_code not in (202, _NOT_FOUND):
            raise self._fail(response, "to stop the run")

    def cleanup(self, handle: RunHandle) -> None:
        """Remove the container through the launcher, then the launch directory here."""
        response = self._call("DELETE", f"/runs/{handle.run_key}/{handle.launch_id}")
        if response.status_code not in (204, _NOT_FOUND):
            raise self._fail(response, "to remove the run")
        remove_launch_dir(
            handle.run_dir, handle.run_key, handle.launch_id, runs_root=self._runs_root
        )

    def attach(self, data: Mapping[str, Any]) -> RunHandle:
        """Rebuild a persisted handle; ``status`` reports ``gone`` if the container is not there."""
        return RunHandle.from_json(data)

    def check_image(self, image: ImageRef) -> None:
        """Ask the launcher to make sure it can run ``image``.

        Raises:
            ImageUnavailable: If it is not allowed or not in its registry.
            ExecutorUnavailable: If the launcher or the registry cannot be reached.
        """
        response = self._call("POST", "/images/check", json={"image": str(image)}, slow=True)
        if response.status_code in (_NOT_FOUND, _FORBIDDEN):
            raise ImageUnavailable(f"image {image}: {_detail(response)}")
        if response.status_code != 200:
            raise self._fail(response, "to check the image")

    def list_runs(self) -> list[RunHandle]:
        """The deployment's containers, as the launcher sees them."""
        response = self._call("GET", "/runs")
        if response.status_code != 200:
            raise self._fail(response, "to list runs")
        found: list[RunHandle] = []
        for item in response.json():
            try:
                found.append(RunHandle.from_json(item))
            except (KeyError, ValueError, TypeError):  # incl. InvalidRunHandle
                log.warning("skipping a run with a malformed handle from the launcher")
        return [
            RunHandle(
                kind=self.kind,
                role=h.role,
                run_key=h.run_key,
                launch_id=h.launch_id,
                ref=h.ref,
                run_dir=str(self._runs_root / h.run_key),
                image=h.image,
                started_at=h.started_at,
                queue=h.queue,
            )
            for h in found
        ]


def _detail(response: httpx.Response) -> str:
    try:
        return str(response.json().get("detail", response.text))[:300]
    except (ValueError, AttributeError):
        return response.text[:300]
