"""Host directories behind the persistent volumes of a compose deployment (``storage.data_dir``).

Docker's local driver refuses to mount a bind volume whose device directory is missing, so the
directories are created before ``docker compose`` runs. Scratch volumes (``workdir-*``: temporary
files of the workers and the monitor, rebuilt on every job) stay Docker-managed.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path

from peyto.deploy.config import DeployConfig

__all__ = [
    "PERSISTENT_VOLUMES",
    "data_dir_problems",
    "ensure_data_dirs",
    "volume_dirs",
]

# Volumes that hold data worth keeping, per target. The cloud overlay keeps MLflow artifacts in
# MinIO (mlartifacts is unused there) and adds the Caddy state, which holds the local CA.
_DEV = (
    "pgdata",
    "feastdata",
    "marquezdata",
    "mlartifacts",
    "schedulerdata",
    "prefectdata",
    "registry-data",
    "peyto-runs",
)
_CLOUD = (*(v for v in _DEV if v != "mlartifacts"), "miniodata", "caddy-data")
PERSISTENT_VOLUMES = {"compose": _DEV, "compose-cloud": _CLOUD}


def volume_dirs(config: DeployConfig) -> dict[str, Path]:
    """Volume name -> host directory it is bound to; empty without ``storage.data_dir``."""
    if config.storage.data_dir is None:
        return {}
    root = Path(config.storage.data_dir) / config.name  # one folder per deployment
    return {name: root / name for name in PERSISTENT_VOLUMES.get(config.target, ())}


def ensure_data_dirs(config: DeployConfig) -> list[Path]:
    """Create the data directory, its ``<name>`` folder and one per persistent volume.

    Returns the folders that were new.

    Raises:
        OSError: A directory cannot be created (permissions), or a file is in the way
            (``NotADirectoryError``).
    """
    created = []
    for path in _all_dirs(config):
        if path.exists() and not path.is_dir():
            raise NotADirectoryError(errno.ENOTDIR, "not a directory", str(path))
        if not path.is_dir():
            path.mkdir(parents=True, exist_ok=True)
            created.append(path)
    return created


def data_dir_problems(config: DeployConfig) -> list[str]:
    """Missing directories, and a data directory this user cannot write to.

    Only the data directory itself is tested for writing: the folders inside belong to the
    container users after the first start (Postgres changes the owner of its own).
    """
    if config.storage.data_dir is None:
        return []
    root = Path(config.storage.data_dir)
    problems = []
    for path in _all_dirs(config):
        if path.exists() and not path.is_dir():
            problems.append(f"not a directory: {path}")
        elif not path.exists():
            problems.append(f"missing data dir: {path}")
    if root.is_dir() and not os.access(root, os.W_OK | os.X_OK):
        problems.append(f"data dir is not writable by this user: {root}")
    return problems


def _all_dirs(config: DeployConfig) -> list[Path]:
    if config.storage.data_dir is None:
        return []
    root = Path(config.storage.data_dir)
    return [root, root / config.name, *volume_dirs(config).values()]
