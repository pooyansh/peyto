"""The Docker adapter: a model run as a short-lived container with a fixed, locked-down template.

The template is never taken from a request. A container has no network, a read-only root, a
small ``/tmp``, no capabilities, a non-root user, memory and process limits from the resource
profile and an environment of ``HOME=/tmp`` only (no DSN, no secret). It is not removed on exit
(a finished run is read back first and cleaned up by the worker), and it carries labels so the
sweeper can find the deployment's runs.

Two mount modes exist. ``volume`` mounts subpaths of one named volume (``<run_key>/in`` read
only, ``<run_key>/launches/<id>/out`` read-write, Docker Engine 26 or newer), and is what
``peyto-launcher`` uses. ``bind`` mounts host directories and is for tests and for workers
that run on the Docker host. Using this class directly gives its process the Docker socket,
which is a root-equivalent grant (docs/deploy.md).
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import docker
from docker import errors as docker_errors
from docker.types import DeviceRequest, Mount

from peyto.executor.port import (
    ExecutorError,
    ExecutorUnavailable,
    ImageRef,
    ImageUnavailable,
    LaunchSpec,
    PreparedRun,
    RunFailed,
    RunHandle,
    RunOutcome,
    RunStatus,
)
from peyto.executor.rundir import read_outcome, remove_launch_dir, reuse_launch_ids
from peyto.images.sandbox import RUNNER_USER

__all__ = [
    "CONTAINER_RUNS",
    "BindMounts",
    "DockerExecutor",
    "EngineTooOld",
    "LaunchSpec",
    "VolumeMounts",
    "bind",
    "container_spec",
    "run_labels",
    "volume",
]

log = logging.getLogger(__name__)

STORAGE_OPT_ENV = "PEYTO_DOCKER_STORAGE_OPT"
_TRUE = frozenset({"on", "1", "true", "yes"})

CONTAINER_RUNS = "/runs"  # where a run directory appears inside a model container
KILL_GRACE_SECONDS = 30
PIDS_LIMIT = 512
TMP_SIZE = "size=1g,mode=1777"
NANO_CPUS = 1_000_000_000
MIN_VOLUME_API = (1, 45)  # volume subpaths
LABEL_PREFIX = "peyto."
REUSE_PREFIX = "launches/"
_STARTED_STATES = frozenset({"created", "running", "restarting", "paused"})


class EngineTooOld(ExecutorError):
    """The Docker Engine does not support volume subpaths (Engine 26 or newer is needed)."""


@dataclass(frozen=True)
class VolumeMounts:
    """Subpaths of one named volume (Docker Engine 26 or newer)."""

    name: str


@dataclass(frozen=True)
class BindMounts:
    """Directories of the Docker host; ``user`` overrides the container user (tests only)."""

    runs_dir: Path
    user: str | None = None


Mounts = VolumeMounts | BindMounts


def volume(name: str) -> VolumeMounts:
    """Mount subpaths of the volume ``name``."""
    return VolumeMounts(name)


def bind(host_runs_dir: Path, user: str | None = None) -> BindMounts:
    """Bind-mount directories of ``host_runs_dir``; ``user`` replaces ``10001:10001``."""
    return BindMounts(host_runs_dir, user)


def run_labels(
    spec: LaunchSpec, deployment: str, started_at: datetime, **extra: str
) -> dict[str, str]:
    """The labels of a run's container; only the executor sets them."""
    labels = {
        "peyto.deployment": deployment,
        "peyto.run_key": spec.run_key,
        "peyto.launch_id": spec.launch_id,
        "peyto.role": spec.role,
        "peyto.job": spec.job_id,
        "peyto.queue": spec.queue or "",
        "peyto.started_at": started_at.astimezone(UTC).isoformat(),
    }
    labels.update(extra)
    return labels


def _mount(mounts: Mounts, key: str, subpath: str, target: str, *, read_only: bool) -> Mount:
    if isinstance(mounts, VolumeMounts):
        return Mount(
            target=target,
            source=mounts.name,
            type="volume",
            read_only=read_only,
            subpath=f"{key}/{subpath}",
        )
    return Mount(
        target=target,
        source=str(mounts.runs_dir / key / subpath),
        type="bind",
        read_only=read_only,
    )


def _mount_list(mounts: Mounts, spec: LaunchSpec) -> list[Mount]:
    key, root = spec.run_key, f"{CONTAINER_RUNS}/{spec.run_key}"
    found = [_mount(mounts, key, "in", f"{root}/in", read_only=True)]
    # Earlier launches' outputs, read-only, so the runner can reuse their finished folds.
    for earlier in spec.reuse_launches:
        sub = f"launches/{earlier}/out"
        found.append(_mount(mounts, key, sub, f"{root}/{sub}", read_only=True))
    sub = f"launches/{spec.launch_id}/out"
    found.append(_mount(mounts, key, sub, f"{root}/{sub}", read_only=False))
    return found


def container_spec(
    spec: LaunchSpec,
    mounts: Mounts,
    labels: Mapping[str, str],
    *,
    storage_opt: bool = False,
) -> dict[str, Any]:
    """The keyword arguments of ``containers.create``: the fixed, locked-down template.

    Pure: nothing here depends on a request but the image, the profile and the run's ids.
    ``storage_opt`` adds a ``size`` limit from the profile's ``disk_gib``; the daemon accepts it
    only on overlay2 over XFS mounted with ``pquota``, so it is opt-in.
    """
    profile = spec.profile
    memory = f"{profile.memory_mib}m"
    user = RUNNER_USER
    if isinstance(mounts, BindMounts) and mounts.user is not None:
        user = mounts.user  # bind mode only: tests run as the host uid
    body: dict[str, Any] = {
        "image": str(spec.image),
        "command": [
            "run",
            "--dir",
            f"{CONTAINER_RUNS}/{spec.run_key}",
            "--launch",
            spec.launch_id,
        ],
        "name": f"peyto-{spec.run_key[:12]}-{spec.launch_id}",
        "nano_cpus": int(profile.cpu * NANO_CPUS),
        "mem_limit": memory,
        "memswap_limit": memory,  # no swap
        "pids_limit": PIDS_LIMIT,
        "read_only": True,
        "tmpfs": {"/tmp": TMP_SIZE},
        "network_mode": "none",
        "user": user,
        "cap_drop": ["ALL"],
        "security_opt": ["no-new-privileges:true"],
        "init": True,
        "environment": {"HOME": "/tmp"},
        "labels": dict(labels),
        "mounts": _mount_list(mounts, spec),
        "detach": True,
    }  # no auto_remove: a finished run is read back before its container goes
    if storage_opt:
        body["storage_opt"] = {"size": f"{profile.disk_gib}G"}
    if profile.gpu > 0:
        body["device_requests"] = [DeviceRequest(count=profile.gpu, capabilities=[["gpu"]])]
    return body


def _connect() -> Any:
    """A client for the daemon of the environment; the socket may be unreadable or absent."""
    try:
        return docker.from_env(version="auto")
    except (docker_errors.DockerException, OSError) as exc:
        raise ExecutorUnavailable(f"cannot reach the Docker daemon: {exc}") from exc


def _api_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _spawn(task: Callable[[], None]) -> None:
    threading.Thread(target=task, name="peyto-docker-stop", daemon=True).start()


class DockerExecutor:
    """Runs model runs as containers through the Docker API."""

    kind: ClassVar[str] = "docker"
    detachable: ClassVar[bool] = True
    file_based: ClassVar[bool] = True

    def __init__(
        self,
        mounts: Mounts,
        *,
        client: Any = None,
        deployment: str = "peyto",
        kill_grace_seconds: int = KILL_GRACE_SECONDS,
        spawn: Callable[[Callable[[], None]], None] = _spawn,
        enforce_disk: bool | None = None,
    ) -> None:
        self._enforce_disk = (
            os.environ.get(STORAGE_OPT_ENV, "").lower() in _TRUE
            if enforce_disk is None
            else enforce_disk
        )
        self._client = client if client is not None else _connect()
        self._mounts = mounts
        self._deployment = deployment
        self._grace = kill_grace_seconds
        self._spawn = spawn
        self._check_engine()
        if not self._enforce_disk:
            log.info(
                "profile disk_gib is not enforced on Docker (set %s=on on overlay2/XFS with "
                "pquota to pass storage_opt); out/ is bounded only by the artifact budget",
                STORAGE_OPT_ENV,
            )

    @property
    def enforces_disk(self) -> bool:
        """Whether containers are created with a ``storage_opt`` size from ``disk_gib``."""
        return self._enforce_disk

    def _check_engine(self) -> None:
        try:
            api = str(self._client.version()["ApiVersion"])
            live_restore = self._client.info().get("LiveRestoreEnabled")
        except (docker_errors.DockerException, OSError) as exc:
            raise ExecutorUnavailable(f"cannot reach the Docker daemon: {exc}") from exc
        if isinstance(self._mounts, VolumeMounts) and _api_tuple(api) < MIN_VOLUME_API:
            raise EngineTooOld(
                f"Docker API {api} is too old for volume subpaths (needs Docker Engine 26 or newer)"
            )
        if live_restore is False:
            log.warning(
                "Docker live-restore is off: a daemon restart kills every running model "
                'container; set "live-restore": true in daemon.json'
            )

    def launch(self, spec: LaunchSpec) -> RunHandle:
        """Start the container of ``spec``; idempotent by ``(run_key, launch_id)``.

        A launch that already exists is returned as it is (a client that timed out may retry the
        same launch). Other containers of the run still running are stopped first.

        Raises:
            ImageUnavailable: If the image is missing.
            RunFailed: If Docker refuses the container (a permanent error).
            ExecutorUnavailable: If the daemon cannot be reached or failed.
        """
        existing = self.find(spec.run_key, spec.launch_id)
        if existing is not None:
            return existing
        self._stop_siblings(spec.run_key)
        self.check_image(spec.image)
        started_at = datetime.now(UTC)
        body = container_spec(
            spec,
            self._mounts,
            run_labels(spec, self._deployment, started_at),
            storage_opt=self._enforce_disk,
        )
        container = self._create_and_start(spec, body)
        run_dir = "" if isinstance(self._mounts, VolumeMounts) else self._host_run_dir(spec.run_key)
        return RunHandle(
            kind=self.kind,
            role=spec.role,
            run_key=spec.run_key,
            launch_id=spec.launch_id,
            ref=str(container.id),
            run_dir=run_dir,
            image=str(spec.image),
            started_at=started_at,
            queue=spec.queue,
        )

    def _create_and_start(self, spec: LaunchSpec, body: dict[str, Any]) -> Any:
        container = None
        try:
            container = self._client.containers.create(**body)
            container.start()
        except docker_errors.ImageNotFound as exc:
            self._discard(container)
            raise ImageUnavailable(f"image {spec.image} is not available here") from exc
        except docker_errors.APIError as exc:
            self._discard(container)
            if exc.status_code is not None and 400 <= exc.status_code < 500:
                reason = exc.explanation or str(exc)
                raise RunFailed(f"Docker refused the model container: {reason}") from exc
            raise ExecutorUnavailable(f"cannot start the model container: {exc}") from exc
        except (docker_errors.DockerException, OSError) as exc:
            self._discard(container)
            raise ExecutorUnavailable(f"cannot start the model container: {exc}") from exc
        return container

    def _discard(self, container: Any) -> None:
        """Remove a container that was created but never ran (it would leak otherwise)."""
        if container is None:
            return
        try:
            container.remove(force=True)
        except (docker_errors.DockerException, OSError):
            log.exception("could not remove container %s after a failed start", container.id)

    def _host_run_dir(self, run_key: str) -> str:
        assert isinstance(self._mounts, BindMounts)
        return str(self._mounts.runs_dir / run_key)

    def _stop_siblings(self, run_key: str) -> None:
        try:
            found = self._client.containers.list(
                filters={
                    "label": [
                        f"peyto.deployment={self._deployment}",
                        f"peyto.run_key={run_key}",
                    ],
                    "status": "running",
                }
            )
            for container in found:
                container.stop(timeout=self._grace)
        except docker_errors.NotFound:
            return
        except (docker_errors.DockerException, OSError) as exc:
            raise ExecutorUnavailable(f"cannot stop earlier containers of the run: {exc}") from exc

    def start(self, run: PreparedRun) -> RunHandle:
        """Launch the container of a prepared run; returns at once."""
        if run.image is None:
            raise ImageUnavailable("a container run needs a model image")
        request = run.request
        spec = LaunchSpec(
            image=run.image,
            run_key=request.run_key,
            launch_id=run.launch_id,
            profile=run.profile,
            role=request.role,
            job_id=run.job_id,
            queue=run.queue,
            reuse_launches=reuse_launch_ids(request.reuse),
        )
        return self.launch(spec)

    def status(self, handle: RunHandle) -> RunStatus:
        """Running, exited (with the exit code, and whether it ran out of memory) or gone."""
        if not handle.ref:  # recorded before the start answered: look it up by its labels
            found = self.find(handle.run_key, handle.launch_id)
            if found is None:
                return RunStatus("gone")
            handle = found
        try:
            state = self._client.containers.get(handle.ref).attrs["State"]
        except docker_errors.NotFound:
            return RunStatus("gone")
        except (docker_errors.DockerException, OSError) as exc:
            raise ExecutorUnavailable(f"cannot inspect the model container: {exc}") from exc
        if state.get("Status") in _STARTED_STATES:
            return RunStatus("running")
        return RunStatus(
            "exited",
            exit_code=int(state.get("ExitCode", 0)),
            oom=bool(state.get("OOMKilled", False)),
        )

    def result(self, handle: RunHandle) -> RunOutcome:
        """Read and validate the launch's output files (this process must see them)."""
        return read_outcome(Path(handle.run_dir), handle.launch_id, self.status(handle))

    def kill(self, handle: RunHandle, reason: str) -> None:
        """SIGTERM, a grace period, then SIGKILL; returns before the container is dead."""
        log.info("stopping run %s: %s", handle.run_key, reason)

        def stop() -> None:
            try:
                self._client.containers.get(handle.ref).stop(timeout=self._grace)
            except docker_errors.NotFound:
                return
            except (docker_errors.DockerException, OSError):
                log.exception("could not stop container of run %s", handle.run_key)

        self._spawn(stop)

    def cleanup(self, handle: RunHandle) -> None:
        """Remove the container, then (when this process can see the files) the launch dir."""
        try:
            self._client.containers.get(handle.ref).remove(force=True)
        except docker_errors.NotFound:
            pass
        except (docker_errors.DockerException, OSError) as exc:
            raise ExecutorUnavailable(f"cannot remove the model container: {exc}") from exc
        if isinstance(self._mounts, BindMounts) and handle.run_dir:
            remove_launch_dir(
                handle.run_dir,
                handle.run_key,
                handle.launch_id,
                runs_root=self._mounts.runs_dir,
            )

    def attach(self, data: Mapping[str, Any]) -> RunHandle:
        """Rebuild a persisted handle; ``status`` reports ``gone`` if the container is not there."""
        return RunHandle.from_json(data)

    def check_image(self, image: ImageRef) -> None:
        """Make sure the image is here, pulling it by digest if it is not.

        Raises:
            ImageUnavailable: If the registry does not have it.
            ExecutorUnavailable: If the daemon or the registry cannot be reached.
        """
        try:
            self._client.images.get(str(image))
            return
        except docker_errors.ImageNotFound:
            pass
        except (docker_errors.DockerException, OSError) as exc:
            raise ExecutorUnavailable(f"cannot look up image {image}: {exc}") from exc
        try:
            self._client.images.pull(str(image))
        except docker_errors.NotFound as exc:  # ImageNotFound is a NotFound
            raise ImageUnavailable(f"image {image} was not found in its registry") from exc
        except docker_errors.APIError as exc:
            if exc.status_code == 404:
                raise ImageUnavailable(f"image {image} was not found in its registry") from exc
            raise ExecutorUnavailable(f"cannot pull image {image}: {exc}") from exc
        except (docker_errors.DockerException, OSError) as exc:
            raise ExecutorUnavailable(f"cannot pull image {image}: {exc}") from exc

    def list_runs(self) -> list[RunHandle]:
        """This deployment's containers, running or not, as handles (for the sweeper)."""
        try:
            found = self._client.containers.list(
                all=True, filters={"label": f"peyto.deployment={self._deployment}"}
            )
        except (docker_errors.DockerException, OSError) as exc:
            raise ExecutorUnavailable(f"cannot list model containers: {exc}") from exc
        return [handle for c in found if (handle := self._safe_handle(c)) is not None]

    def _safe_handle(self, container: Any) -> RunHandle | None:
        """The handle of a labelled container, or ``None`` when its labels are malformed."""
        try:
            return self._handle_of(container)
        except (KeyError, ValueError, TypeError, AttributeError):
            log.warning("skipping container %s: malformed peyto labels", container.id)
            return None

    def find(self, run_key: str, launch_id: str) -> RunHandle | None:
        """The container of one launch of this deployment, or ``None``."""
        try:
            found = self._client.containers.list(
                all=True,
                filters={
                    "label": [
                        f"peyto.deployment={self._deployment}",
                        f"peyto.run_key={run_key}",
                        f"peyto.launch_id={launch_id}",
                    ]
                },
            )
        except (docker_errors.DockerException, OSError) as exc:
            raise ExecutorUnavailable(f"cannot look up the model container: {exc}") from exc
        return self._safe_handle(found[0]) if found else None

    def _handle_of(self, container: Any) -> RunHandle:
        labels: Mapping[str, str] = container.labels
        key = labels["peyto.run_key"]
        run_dir = "" if isinstance(self._mounts, VolumeMounts) else self._host_run_dir(key)
        return RunHandle(
            kind=self.kind,
            role=labels.get("peyto.role", "train"),  # type: ignore[arg-type]
            run_key=key,
            launch_id=labels["peyto.launch_id"],
            ref=str(container.id),
            run_dir=run_dir,
            image=None,
            started_at=datetime.fromisoformat(labels["peyto.started_at"]),
            queue=labels.get("peyto.queue") or None,
        )
