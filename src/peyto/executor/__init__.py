"""Executors: where a model run happens (in-process, a child process, later a container)."""

from __future__ import annotations

from collections.abc import Mapping

from peyto.executor.port import Executor

__all__ = ["BACKENDS", "build_executor", "container_backend", "executor_for"]

BACKENDS = ("inprocess", "subprocess")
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
    raise ValueError(f"unknown executor {kind!r}; available: {', '.join(BACKENDS)}")


def build_executor(env: Mapping[str, str]) -> Executor:
    """The executor ``PEYTO_EXECUTOR`` names (default ``inprocess``).

    Raises:
        ValueError: If the value is not an available backend.
    """
    return executor_for(env.get(ENV_VAR) or _DEFAULT)


def container_backend(env: Mapping[str, str]) -> bool:
    """Whether the deployment's workers can run model containers.

    The API and the monitor do not run models; they read ``PEYTO_EXECUTOR_BACKEND`` (the
    workers' ``PEYTO_EXECUTOR``) to refuse work the workers could not place.
    """
    return env.get(BACKEND_ENV_VAR, _DEFAULT) in CONTAINER_BACKENDS
