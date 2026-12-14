"""The Executor port: one model run (a fit, an incremental fit, a predict or a batch of folds).

The worker stays the job runner: it claims, heartbeats, reads features, scores, publishes and
finishes. An executor runs only the code that imports a plugin, in this process, in a child
process, or (later) in a container.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol

from peyto.contracts import Forecaster
from peyto.jobqueue.client import LeaseLost
from peyto.runner.contract import Op, Role, RunRequest, format_ts
from peyto.runner.ops import RunOutcome

if TYPE_CHECKING:
    from peyto.runner.ops import Workspace

__all__ = [
    "DEFAULT_PROFILE",
    "LAUNCH_ID_PATTERN",
    "PROFILE_NAME_PATTERN",
    "RUN_KEY_PATTERN",
    "WALL_GRACE_SECONDS",
    "Detached",
    "Executor",
    "ExecutorError",
    "ExecutorUnavailable",
    "ImageRef",
    "ImageUnavailable",
    "InvalidRunHandle",
    "LaunchSpec",
    "PreparedRun",
    "ResourceProfile",
    "RunFailed",
    "RunHandle",
    "RunOutcome",
    "RunStatus",
    "RunTimedOut",
    "check_run_ids",
    "wait_for",
]

PROFILE_NAME_PATTERN = r"^[a-z][a-z0-9-]{0,31}$"  # also what ``model.compute`` accepts
WALL_GRACE_SECONDS = 60  # past the runner's own wall time, the executor kills
RUN_KEY_PATTERN = r"^[0-9a-f]{32}$"  # compute_run_key: sha256 truncated to 32 hex characters
LAUNCH_ID_PATTERN = r"^[0-9a-f]{16}$"  # new_launch_id: 8 random bytes in hex
_RUN_KEY = re.compile(r"[0-9a-f]{32}")
_LAUNCH_ID = re.compile(r"[0-9a-f]{16}")
DEFAULT_WALL_SECONDS = 21600
DEFAULT_DISK_GIB = 21
_DIGEST = re.compile(r"^(?P<name>[^@\s]+)@sha256:(?P<digest>[0-9a-f]{64})$")
_PATH = re.compile(r"^[a-z0-9]+(?:[._-][a-z0-9]+)*(?:/[a-z0-9]+(?:[._-][a-z0-9]+)*)*$")
_POLL_SECONDS = 5.0


class ExecutorError(Exception):
    """Base class of executor failures."""


class InvalidRunHandle(ExecutorError, ValueError):
    """A run handle (from the database, a container label or the launcher) is not well formed.

    The run key and launch id become directory names that may be deleted, so only the exact
    formats the platform generates are accepted.
    """


def check_run_ids(run_key: str, launch_id: str) -> None:
    """Raise :class:`InvalidRunHandle` unless both ids have the format the platform generates."""
    if not isinstance(run_key, str) or not _RUN_KEY.fullmatch(run_key):
        raise InvalidRunHandle(f"malformed run key {str(run_key)[:40]!r}")
    if not isinstance(launch_id, str) or not _LAUNCH_ID.fullmatch(launch_id):
        raise InvalidRunHandle(f"malformed launch id {str(launch_id)[:40]!r}")


class RunFailed(ExecutorError):
    """The run ended in an error (or its output was invalid); the message says why.

    Attributes:
        category: The runner's error category (``plugin``, ``input``, ``model``, ...), if known.
    """

    def __init__(self, message: str, *, category: str | None = None) -> None:
        super().__init__(message)
        self.category = category


class RunTimedOut(RunFailed):
    """The run exceeded its wall time and was killed."""


class ExecutorUnavailable(ExecutorError):
    """A transient problem: the run vanished, the executor is unreachable or out of capacity."""


class ImageUnavailable(ExecutorError):
    """The model image is missing or cannot be pulled (permanent until it is built)."""


class Detached(ExecutorError):
    """The worker stopped waiting for a run it left running on purpose."""


@dataclass(frozen=True)
class ImageRef:
    """A fully qualified image pinned by digest: ``<registry host>/<path>@sha256:<64 hex>``."""

    registry: str
    path: str
    digest: str

    @classmethod
    def parse(cls, text: str) -> ImageRef:
        """Parse ``text``; tags and bare (Docker Hub style) names are refused.

        Raises:
            ValueError: If ``text`` is not a digest-pinned reference with a registry host.
        """
        match = _DIGEST.match(text)
        if match is None:
            raise ValueError(f"image {text!r} must be pinned by digest (name@sha256:<64 hex>)")
        host, _, path = match["name"].partition("/")
        if not path or not (("." in host) or (":" in host) or host == "localhost"):
            raise ValueError(f"image {text!r} must start with a registry host (for example ecr)")
        if not _PATH.match(path):
            raise ValueError(f"image {text!r} has an invalid repository path")
        return cls(host, path, match["digest"])

    @property
    def repository(self) -> str:
        """``<registry host>/<path>``."""
        return f"{self.registry}/{self.path}"

    def __str__(self) -> str:
        return f"{self.repository}@sha256:{self.digest}"


@dataclass(frozen=True)
class ResourceProfile:
    """Limits of one run: cores, memory, accelerators, wall time and isolation."""

    name: str
    cpu: float
    memory_mib: int
    gpu: int = 0
    wall_seconds: int = DEFAULT_WALL_SECONDS
    disk_gib: int = DEFAULT_DISK_GIB
    isolated: bool = False

    def __post_init__(self) -> None:
        if self.cpu <= 0 or self.memory_mib <= 0 or self.wall_seconds <= 0 or self.gpu < 0:
            raise ValueError(f"profile {self.name!r} has a non-positive limit")
        if self.gpu > 0 and not self.isolated:
            object.__setattr__(self, "isolated", True)  # a GPU implies isolation


DEFAULT_PROFILE = ResourceProfile("default", cpu=1.0, memory_mib=2048)


@dataclass(frozen=True)
class RunHandle:
    """A started run, small enough to persist in a run manifest and rebuild with ``attach``."""

    kind: str
    role: Role
    run_key: str
    launch_id: str
    ref: str
    run_dir: str
    image: str | None
    started_at: datetime
    queue: str | None = None

    def __post_init__(self) -> None:
        check_run_ids(self.run_key, self.launch_id)

    def to_json(self) -> dict[str, Any]:
        """The handle as JSON-ready data."""
        return {
            "kind": self.kind,
            "role": self.role,
            "run_key": self.run_key,
            "launch_id": self.launch_id,
            "ref": self.ref,
            "run_dir": self.run_dir,
            "image": self.image,
            "started_at": format_ts(self.started_at),
            "queue": self.queue,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> RunHandle:
        """Rebuild a handle written by :meth:`to_json`.

        Raises:
            InvalidRunHandle: If the run key or the launch id is not in the platform's format.
        """
        return cls(
            kind=data["kind"],
            role=data["role"],
            run_key=data["run_key"],
            launch_id=data["launch_id"],
            ref=data["ref"],
            run_dir=data["run_dir"],
            image=data.get("image"),
            started_at=datetime.fromisoformat(data["started_at"]).astimezone(UTC),
            queue=data.get("queue"),
        )


@dataclass(frozen=True)
class RunStatus:
    """Where a run is: running, exited (with a code, and whether it ran out of memory) or gone."""

    state: Literal["running", "exited", "gone"]
    exit_code: int | None = None
    oom: bool = False


@dataclass(frozen=True)
class LaunchSpec:
    """What a container or ECS task needs to know about one launch (the rest is the template)."""

    image: ImageRef
    run_key: str
    launch_id: str
    profile: ResourceProfile
    role: Role = "train"
    job_id: str = ""
    queue: str | None = None
    reuse_launches: tuple[str, ...] = ()  # earlier launches whose fold files may be reused


@dataclass(frozen=True)
class PreparedRun:
    """A run ready to start.

    Attributes:
        request: What to run.
        launch_id: This launch's id (one per start; never shares an ``out`` directory).
        run_dir: The run directory (``in`` and ``launches/<launch_id>/out`` exist for
            file-based executors).
        image: The model image to run in, or ``None`` for this deployment's own environment.
        profile: Resource limits.
        job_id: The job the run belongs to (labels, logs).
        queue: Its queue.
        workspace: The in-memory inputs; set only for the in-process executor.
        check: Called between folds by the in-process executor (the lease keeper's check).
        plugins: Installed plugin classes the in-process executor runs against (default:
            discovery).
    """

    request: RunRequest
    launch_id: str
    run_dir: Path
    image: ImageRef | None = None
    profile: ResourceProfile = DEFAULT_PROFILE
    job_id: str = ""
    queue: str | None = None
    workspace: Workspace | None = None
    check: Callable[[], None] | None = None
    plugins: Mapping[str, type[Forecaster]] | None = None

    @property
    def op(self) -> Op:
        """The operation to run."""
        return self.request.op


class Executor(Protocol):
    """Runs one model run and reports on it."""

    kind: ClassVar[str]
    detachable: ClassVar[bool]
    file_based: ClassVar[bool]

    def start(self, run: PreparedRun) -> RunHandle:
        """Start the run (the in-process executor finishes it before returning)."""
        ...

    def status(self, handle: RunHandle) -> RunStatus:
        """Where the run is now."""
        ...

    def result(self, handle: RunHandle) -> RunOutcome:
        """Read and re-validate the outputs of an exited run.

        Raises:
            RunFailed: If the run failed or its output is invalid.
            ExecutorUnavailable: If it ended for a transient reason.
        """
        ...

    def kill(self, handle: RunHandle, reason: str) -> None:
        """Stop the run; idempotent, and may return before it is dead."""
        ...

    def cleanup(self, handle: RunHandle) -> None:
        """Remove the run's record and its launch directory."""
        ...

    def attach(self, data: Mapping[str, Any]) -> RunHandle:
        """Rebuild a persisted handle; its run may be gone."""
        ...

    def check_image(self, image: ImageRef) -> None:
        """Raise ``ImageUnavailable`` if the image cannot be run here."""
        ...

    def list_runs(self) -> list[RunHandle]:
        """This deployment's runs, for the sweeper."""
        ...


def _now() -> datetime:
    return datetime.now(UTC)


def wait_for(
    executor: Executor,
    handle: RunHandle,
    *,
    check: Callable[[], None],
    detaching: threading.Event | None,
    confirm_ended: Callable[[], bool | None],
    wall_seconds: int,
    poll_seconds: float = _POLL_SECONDS,
    clock: Callable[[], datetime] = _now,
    sleep: Callable[[float], None] = time.sleep,
) -> RunStatus:
    """Poll a run until it exits, keeping the lease alive.

    The wall time is measured from ``handle.started_at`` (which survives adoption); past
    ``wall_seconds`` plus a grace period the run is killed. When ``check`` reports a lost
    lease: with ``detaching`` set the run is left alone and ``Detached`` is raised; otherwise
    ``confirm_ended`` reads the job's state on a fresh connection and the run is killed only
    when the job is known to have ended (cancelled, failed or succeeded). A database blip or a
    job another worker already adopted never kills a running fit. ``LeaseLost`` is re-raised.

    Raises:
        RunTimedOut: If the wall time ran out.
        ExecutorUnavailable: If the run vanished.
        Detached: If the lease was lost while detaching.
        LeaseLost: If the lease was lost.
    """
    limit = wall_seconds + WALL_GRACE_SECONDS
    while True:
        status = executor.status(handle)
        if status.state == "exited":
            return status
        if status.state == "gone":
            raise ExecutorUnavailable(f"run {handle.run_key} disappeared")
        if (clock() - handle.started_at).total_seconds() > limit:
            executor.kill(handle, "wall time exceeded")
            raise RunTimedOut(f"timed out after {wall_seconds} s", category="timeout")
        try:
            check()
        except LeaseLost:
            if detaching is not None and detaching.is_set():
                raise Detached(f"left run {handle.run_key} running") from None
            if confirm_ended() is True:
                executor.kill(handle, "job ended")
            raise
        sleep(poll_seconds)
