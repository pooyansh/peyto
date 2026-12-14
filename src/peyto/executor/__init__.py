"""Executors: where a model run happens (in-process, a child process, later a container)."""

from __future__ import annotations

from collections.abc import Mapping

from peyto.executor.port import Executor

__all__ = ["BACKENDS", "build_executor", "container_backend", "executor_for", "is_detachable"]

BACKENDS = ("inprocess", "subprocess", "launcher", "docker", "ecs")
# A subprocess child dies with its worker container and its pid means nothing in another one, so
# only container backends outlive a worker.
DETACHABLE_KINDS = frozenset({"launcher", "docker", "ecs"})
ENV_VAR = "PEYTO_EXECUTOR"
_DEFAULT = "inprocess"
BACKEND_ENV_VAR = "PEYTO_EXECUTOR_BACKEND"
CONTAINER_BACKENDS = frozenset({"launcher", "docker", "ecs"})


def executor_for(kind: str) -> Executor:
    """A new executor of ``kind``.

    Raises:
        ValueError: If ``kind`` is not an available backend.
    """
    if kind == "inprocess":
        from peyto.executor.inprocess import InProcessExecutor

        return InProcessExecutor()
    if kind == "subprocess":
        from peyto.executor.subprocess import SubprocessExecutor

        return SubprocessExecutor()
    if kind in ("launcher", "docker", "ecs"):
        raise ValueError(f"the {kind} executor needs its environment; use build_executor")
    raise ValueError(f"unknown executor {kind!r}; available: {', '.join(BACKENDS)}")


def build_executor(env: Mapping[str, str]) -> Executor:
    """The executor ``PEYTO_EXECUTOR`` names (default ``inprocess``).

    Raises:
        ValueError: If the value is not an available backend.
    """
    kind = env.get(ENV_VAR) or _DEFAULT
    if kind == "launcher":
        from peyto.executor.launcher_client import LauncherExecutor

        return LauncherExecutor.from_env(env)
    if kind == "docker":
        return _docker_executor(env)
    if kind == "ecs":
        from peyto.executor.ecs import EcsExecutor

        return EcsExecutor.from_env(env)
    return executor_for(kind)


def _docker_executor(env: Mapping[str, str]) -> Executor:
    """The Docker adapter used directly: bind mounts of ``PEYTO_RUNS_DIR`` on the Docker host.

    The process then holds the Docker socket, which is a root-equivalent grant; deployments use
    ``launcher`` instead.
    """
    from pathlib import Path

    from peyto.executor.docker import DockerExecutor, bind

    runs = env.get("PEYTO_RUNS_DIR")
    if not runs:
        raise ValueError("PEYTO_EXECUTOR=docker needs PEYTO_RUNS_DIR (a path on the Docker host)")
    return DockerExecutor(bind(Path(runs)), deployment=env.get("PEYTO_DEPLOYMENT") or "peyto")


def is_detachable(kind: str) -> bool:
    """Whether runs of this executor kind outlive the worker process."""
    return kind in DETACHABLE_KINDS


def container_backend(env: Mapping[str, str]) -> bool:
    """Whether the deployment's workers can run model containers.

    The API and the monitor do not run models; they read ``PEYTO_EXECUTOR_BACKEND`` (the
    workers' ``PEYTO_EXECUTOR``) to refuse work the workers could not place.
    """
    return env.get(BACKEND_ENV_VAR, _DEFAULT) in CONTAINER_BACKENDS
