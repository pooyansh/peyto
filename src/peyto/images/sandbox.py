"""``docker run`` command lines for checks that run model code: no network, read-only root."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from peyto.executor.port import ImageRef

__all__ = [
    "MAX_CPUS",
    "MEMORY_LIMIT",
    "PIDS_LIMIT",
    "RUNNER_GID",
    "RUNNER_UID",
    "RUNNER_USER",
    "Mount",
    "cpu_limit",
    "sandbox_command",
]

RUNNER_USER = "10001:10001"
RUNNER_UID = 10001
RUNNER_GID = 10001
MEMORY_LIMIT = "2g"  # a swap limit equal to it means no swap
PIDS_LIMIT = "512"
MAX_CPUS = 2


def cpu_limit() -> str:
    """At most ``MAX_CPUS``, and never more than this host has (docker refuses more)."""
    return str(max(1, min(MAX_CPUS, os.cpu_count() or 1)))


@dataclass(frozen=True)
class Mount:
    """A bind mount of a host directory into the container."""

    source: Path
    target: str
    read_only: bool = False

    def argument(self) -> str:
        """The ``-v`` value."""
        suffix = ":ro" if self.read_only else ""
        return f"{self.source}:{self.target}{suffix}"


def sandbox_command(
    image: ImageRef,
    command: Sequence[str],
    *,
    user: str = RUNNER_USER,
    mounts: Sequence[Mount] = (),
) -> list[str]:
    """``docker run`` of ``image`` with ``command`` as the runner's arguments.

    The container has no network, a read-only root filesystem, a small ``/tmp``, no
    capabilities, cannot gain privileges, and has bounded memory (no swap), processes and CPUs,
    so model code run at build time cannot starve the build host.
    """
    argv = [
        "docker", "run", "--rm",
        "--network", "none",
        "--read-only",
        "--tmpfs", "/tmp",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--memory", MEMORY_LIMIT,
        "--memory-swap", MEMORY_LIMIT,
        "--pids-limit", PIDS_LIMIT,
        "--cpus", cpu_limit(),
        "--user", user,
    ]  # fmt: skip
    for mount in mounts:
        argv += ["-v", mount.argument()]
    return [*argv, str(image), *command]
