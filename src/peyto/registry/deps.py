"""Capture and hash the resolved environment dependencies."""

from __future__ import annotations

import hashlib
import importlib.metadata
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["capture_requirements", "compute_deps_hash", "write_requirements_file"]


def capture_requirements() -> tuple[str, ...]:
    """Return a sorted list of ``name==version`` for every installed distribution.

    Captures the resolved environment of the registering process so models record
    what they were built with. Note: the freeze includes ``peyto`` itself (typically
    an editable install, not on PyPI). Rebuilding an environment from this list requires
    the peyto wheel as well.
    """
    return tuple(
        sorted(
            f"{dist.metadata['Name']}=={dist.version}"
            for dist in importlib.metadata.distributions()
        )
    )


def compute_deps_hash(requirements: tuple[str, ...]) -> str:
    """Return the sha256 hex digest of the sorted requirements list.

    Used as the ``deps_hash`` tag on model versions.
    """
    content = "\n".join(requirements)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def write_requirements_file(path: Path, requirements: tuple[str, ...]) -> None:
    """Write requirements to a file in pip format (one ``name==version`` per line)."""
    path.write_text("\n".join(requirements) + "\n", encoding="utf-8")
