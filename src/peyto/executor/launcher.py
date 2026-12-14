"""``peyto-launcher``: the one service that holds the Docker socket, behind a narrow API.

Mounting ``/var/run/docker.sock`` is root on the Docker host (``containers/create`` accepts
``Privileged``, ``Binds: ["/:/host"]`` and ``PidMode: host``), so a worker never gets it. The
launcher takes a few validated fields and builds every container from the fixed template of
:mod:`peyto.executor.docker`, so even a compromised worker can at most start allowed images,
with no network, as uid 10001, on subpaths of the runs volume. The launcher never touches run
files: the daemon mounts the volume subpaths.

Every request body forbids extra fields. ``run_key`` and ``launch_id`` are volume subpaths, so
they must be hex of a fixed length. The image repository must equal an entry of
``PEYTO_LAUNCHER_ALLOWED_REPOS`` exactly (never as a prefix). Labels are set here, not by the
caller.
"""

from __future__ import annotations

import argparse
import hmac
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Protocol
from uuid import UUID

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from peyto.config.secrets import resolve_or_exit
from peyto.executor.docker import DockerExecutor, EngineTooOld, LaunchSpec, volume
from peyto.executor.port import (
    LAUNCH_ID_PATTERN,
    RUN_KEY_PATTERN,
    ExecutorUnavailable,
    ImageRef,
    ImageUnavailable,
    ResourceProfile,
    RunFailed,
    RunHandle,
    RunStatus,
)
from peyto.executor.profiles import parse as parse_profiles
from peyto.runner.contract import Role

__all__ = [
    "KILL_WORKERS",
    "LauncherBackend",
    "LauncherSettings",
    "create_app",
    "main",
]

log = logging.getLogger(__name__)

QUEUES = ("experiment", "inference", "monitoring")
KILL_WORKERS = 4
EXIT_BAD_CONFIG = 2
DEFAULT_PORT = 8090
_PLACEHOLDER_DIGEST = "0" * 64
MAX_REUSE = 32

RunKey = Annotated[str, Field(pattern=RUN_KEY_PATTERN)]
LaunchId = Annotated[str, Field(pattern=LAUNCH_ID_PATTERN)]


class LauncherBackend(Protocol):
    """What the launcher needs of a Docker executor (a fake in tests)."""

    def launch(self, spec: LaunchSpec) -> RunHandle: ...
    def find(self, run_key: str, launch_id: str) -> RunHandle | None: ...
    def status(self, handle: RunHandle) -> RunStatus: ...
    def kill(self, handle: RunHandle, reason: str) -> None: ...
    def cleanup(self, handle: RunHandle) -> None: ...
    def check_image(self, image: ImageRef) -> None: ...
    def list_runs(self) -> list[RunHandle]: ...


@dataclass(frozen=True)
class LauncherSettings:
    """The launcher's own configuration; callers cannot change any of it.

    Attributes:
        token: The bearer token workers present; ``None`` only with ``insecure_dev``.
        insecure_dev: Accept unauthenticated requests (the dev compose target only).
        allowed_repos: Fully qualified ``registry/path`` repositories images may come from.
        profiles: Resource profiles by name.
        runs_volume: The named volume holding run directories.
        deployment: The label value that marks this deployment's containers.
    """

    token: str | None
    insecure_dev: bool
    allowed_repos: frozenset[str]
    profiles: Mapping[str, ResourceProfile]
    runs_volume: str
    deployment: str

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> LauncherSettings:
        """Read and check the settings.

        Raises:
            ValueError: If the token or the volume is missing, a repository is not fully
                qualified, or the profiles are invalid.
        """
        token = env.get("PEYTO_LAUNCHER_TOKEN") or None
        insecure = env.get("PEYTO_LAUNCHER_INSECURE_DEV") == "1"
        if token is None and not insecure:
            raise ValueError("PEYTO_LAUNCHER_TOKEN is not set (or PEYTO_LAUNCHER_INSECURE_DEV=1)")
        volume_name = env.get("PEYTO_RUNS_VOLUME")
        if not volume_name:
            raise ValueError("PEYTO_RUNS_VOLUME is not set")
        entries = [e.strip() for e in env.get("PEYTO_LAUNCHER_ALLOWED_REPOS", "").split(",")]
        return cls(
            token=token,
            insecure_dev=insecure,
            allowed_repos=frozenset(_qualified(e) for e in entries if e),
            profiles=parse_profiles(env.get("PEYTO_EXECUTOR_PROFILES")),
            runs_volume=volume_name,
            deployment=env.get("PEYTO_DEPLOYMENT") or "peyto",
        )


def _qualified(entry: str) -> str:
    """``entry`` if it is a fully qualified ``registry/path`` repository."""
    try:
        parsed = ImageRef.parse(f"{entry}@sha256:{_PLACEHOLDER_DIGEST}")
    except ValueError as exc:
        raise ValueError(
            f"PEYTO_LAUNCHER_ALLOWED_REPOS entry {entry!r} must be registry/path (fully qualified)"
        ) from exc
    if parsed.repository != entry:
        raise ValueError(f"PEYTO_LAUNCHER_ALLOWED_REPOS entry {entry!r} must be registry/path")
    return entry


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunBody(_Body):
    """``POST /runs``."""

    run_key: RunKey
    launch_id: LaunchId
    image: str
    profile: str
    job: UUID
    queue: Literal["experiment", "inference", "monitoring"]
    role: Role = "train"
    reuse_launches: list[LaunchId] = Field(default_factory=list, max_length=MAX_REUSE)


class KillBody(_Body):
    """``POST /runs/{run_key}/{launch_id}/kill``."""

    reason: str = Field(default="", max_length=200)


class ImageBody(_Body):
    """``POST /images/check``."""

    image: str


def _status_json(status: RunStatus) -> dict[str, Any]:
    return {"state": status.state, "exit_code": status.exit_code, "oom": status.oom}


def create_app(settings: LauncherSettings, backend: LauncherBackend) -> FastAPI:
    """The launcher application over ``backend``."""
    app = FastAPI(title="peyto-launcher", docs_url=None, redoc_url=None, openapi_url=None)
    pool = ThreadPoolExecutor(max_workers=KILL_WORKERS, thread_name_prefix="peyto-launcher-kill")

    def authorize(authorization: Annotated[str | None, Header()] = None) -> None:
        if settings.token is None:
            return  # insecure_dev: checked at start
        presented = (authorization or "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(presented.encode(), settings.token.encode()):
            raise HTTPException(status_code=401, detail="invalid launcher token")

    auth = [Depends(authorize)]

    def allowed_image(text: str) -> ImageRef:
        try:
            image = ImageRef.parse(text)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if image.repository not in settings.allowed_repos:  # exact match, never a prefix
            raise HTTPException(
                status_code=403, detail=f"repository {image.repository} is not allowed"
            )
        return image

    def unavailable(exc: ExecutorUnavailable | ImageUnavailable) -> HTTPException:
        code = 404 if isinstance(exc, ImageUnavailable) else 503
        return HTTPException(status_code=code, detail=str(exc))

    def known(run_key: str, launch_id: str) -> RunHandle:
        try:
            handle = backend.find(run_key, launch_id)
        except ExecutorUnavailable as exc:
            raise unavailable(exc) from exc
        if handle is None:
            raise HTTPException(status_code=404, detail="no such run")
        return handle

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/runs", status_code=201, dependencies=auth)
    def start_run(body: RunBody) -> dict[str, Any]:
        profile = settings.profiles.get(body.profile)
        if profile is None:
            raise HTTPException(status_code=422, detail=f"unknown profile {body.profile!r}")
        spec = LaunchSpec(
            image=allowed_image(body.image),
            run_key=body.run_key,
            launch_id=body.launch_id,
            profile=profile,
            role=body.role,
            job_id=str(body.job),
            queue=body.queue,
            reuse_launches=tuple(body.reuse_launches),
        )
        try:
            return backend.launch(spec).to_json()  # idempotent by (run_key, launch_id)
        except RunFailed as exc:  # Docker refused the container: retrying cannot help
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except (ExecutorUnavailable, ImageUnavailable) as exc:
            raise unavailable(exc) from exc

    @app.get("/runs", dependencies=auth)
    def list_runs() -> list[dict[str, Any]]:
        try:
            return [handle.to_json() for handle in backend.list_runs()]
        except ExecutorUnavailable as exc:
            raise unavailable(exc) from exc

    @app.get("/runs/{run_key}/{launch_id}", dependencies=auth)
    def run_status(run_key: RunKey, launch_id: LaunchId) -> dict[str, Any]:
        handle = known(run_key, launch_id)
        try:
            return _status_json(backend.status(handle))
        except ExecutorUnavailable as exc:
            raise unavailable(exc) from exc

    @app.post("/runs/{run_key}/{launch_id}/kill", status_code=202, dependencies=auth)
    def kill_run(run_key: RunKey, launch_id: LaunchId, body: KillBody) -> dict[str, str]:
        handle = known(run_key, launch_id)
        pool.submit(_kill, backend, handle, body.reason or "killed by the launcher's caller")
        return {"status": "stopping"}

    @app.delete("/runs/{run_key}/{launch_id}", status_code=204, dependencies=auth)
    def remove_run(run_key: RunKey, launch_id: LaunchId) -> None:
        try:
            handle = backend.find(run_key, launch_id)
            if handle is not None:
                backend.cleanup(handle)
        except ExecutorUnavailable as exc:
            raise unavailable(exc) from exc

    @app.post("/images/check", dependencies=auth)
    def check_image(body: ImageBody) -> dict[str, bool]:
        image = allowed_image(body.image)
        try:
            backend.check_image(image)
        except (ExecutorUnavailable, ImageUnavailable) as exc:
            raise unavailable(exc) from exc
        return {"ok": True}

    return app


def _kill(backend: LauncherBackend, handle: RunHandle, reason: str) -> None:
    try:
        backend.kill(handle, reason)
    except Exception:  # a background task: log, never raise into the pool
        log.exception("kill of run %s failed", handle.run_key)


LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
INTERNAL_NETWORK_ENV = "PEYTO_LAUNCHER_INSECURE_NETWORK"


def insecure_bind_problem(
    settings: LauncherSettings, host: str, env: Mapping[str, str]
) -> str | None:
    """Why an unauthenticated launcher may not listen on ``host``, or ``None`` if it may.

    Without a token every caller on the network can start containers, so the dev mode needs a
    loopback bind or an explicit statement (``PEYTO_LAUNCHER_INSECURE_NETWORK=internal``) that
    the network the launcher listens on is an internal one that only trusted callers join.
    """
    if settings.token is not None or not settings.insecure_dev:
        return None
    if host in LOOPBACK_HOSTS or env.get(INTERNAL_NETWORK_ENV) == "internal":
        return None
    return (
        f"PEYTO_LAUNCHER_INSECURE_DEV=1 without a token on {host}: bind 127.0.0.1, set "
        f"PEYTO_LAUNCHER_TOKEN, or set {INTERNAL_NETWORK_ENV}=internal if the network is internal"
    )


_SOCKET_HINT = (
    "\n  If the Docker socket is not readable, set DOCKER_GID to its group id"
    " (stat -c %g /var/run/docker.sock; Docker Desktop: DOCKER_GID=0 in .env)."
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="peyto-launcher", description=__doc__)
    parser.add_argument("--host", default=os.environ.get("PEYTO_LAUNCHER_HOST", "127.0.0.1"))
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("PEYTO_LAUNCHER_PORT", DEFAULT_PORT))
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``peyto-launcher``; exits 2 on a bad configuration or an old engine."""
    resolve_or_exit()
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        settings = LauncherSettings.from_env(os.environ)
        # The app queues kills itself, so the executor's own stop thread is not used.
        backend = DockerExecutor(
            volume(settings.runs_volume),
            deployment=settings.deployment,
            spawn=lambda task: task(),
        )
    except (ValueError, EngineTooOld, ExecutorUnavailable) as exc:
        hint = _SOCKET_HINT if isinstance(exc, ExecutorUnavailable) else ""
        print(f"peyto-launcher: bad config: {exc}{hint}", file=sys.stderr)
        return EXIT_BAD_CONFIG
    problem = insecure_bind_problem(settings, args.host, os.environ)
    if problem is not None:
        print(f"peyto-launcher: {problem}", file=sys.stderr)
        return EXIT_BAD_CONFIG
    if settings.insecure_dev and settings.token is None:
        log.warning("PEYTO_LAUNCHER_INSECURE_DEV=1: the launcher accepts unauthenticated requests")
    uvicorn.run(create_app(settings, backend), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
