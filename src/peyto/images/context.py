"""The build context of a model image: a generated Dockerfile, the lock and local wheels."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from peyto.executor.port import ImageRef
from peyto.images.lock import LocalDist, Lock
from peyto.images.process import Runner

__all__ = ["ContextError", "render_dockerfile", "write_context"]

_PLUGIN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_INSTALL = "uv pip install --system --no-deps --no-cache --find-links /tmp/wheels"
_TEMPLATE = "\n".join(
    (
        "FROM {base_ref}",
        "COPY requirements.lock /tmp/requirements.lock",
        "COPY wheels/ /tmp/wheels/",
        "USER root",
        f"RUN {_INSTALL} -r /tmp/requirements.lock \\",
        "    && uv pip check --system \\",
        "    && rm -rf /tmp/wheels /tmp/requirements.lock \\",
        "    && peyto-model-runner describe --plugin {plugin} > /etc/peyto/plugin.json",
        "USER 10001:10001",
        'ENTRYPOINT ["peyto-model-runner"]',
        "",
    )
)


class ContextError(RuntimeError):
    """The build context cannot be written."""


def render_dockerfile(base: ImageRef, plugin: str) -> str:
    """The Dockerfile of a model image; ``describe`` always names the plugin.

    Raises:
        ContextError: If ``plugin`` is not a plain plugin name.
    """
    if not _PLUGIN_NAME.match(plugin):
        raise ContextError(f"plugin name {plugin!r} is not a plain name")
    return _TEMPLATE.format(base_ref=base, plugin=plugin)


def _add_wheel(dist: LocalDist, wheels: Path, run: Runner) -> None:
    if dist.source.is_file() and dist.source.suffix == ".whl":
        shutil.copy2(dist.source, wheels / dist.source.name)
        return
    result = run(["uv", "build", "--wheel", "--out-dir", str(wheels), str(dist.source)])
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise ContextError(f"cannot build a wheel of {dist.name} from {dist.source}: {detail}")


def write_context(root: Path, *, base: ImageRef, plugin: str, lock: Lock, run: Runner) -> Path:
    """Write the context to ``root``: ``Dockerfile``, ``requirements.lock`` and ``wheels/``.

    Local distributions of the lock are built into wheels (or copied when they already are).

    Args:
        root: The (new) context directory.
        base: The base image, pinned by digest.
        plugin: The plugin to describe in the image.
        lock: The plugin's lock.
        run: Runs ``uv build``.

    Returns:
        ``root``.

    Raises:
        ContextError: If a wheel cannot be built or the plugin name is not plain.
    """
    dockerfile = render_dockerfile(base, plugin)
    wheels = root / "wheels"
    wheels.mkdir(parents=True, exist_ok=True)
    for dist in lock.local_dists:
        _add_wheel(dist, wheels, run)
    (root / "Dockerfile").write_text(dockerfile, encoding="utf-8")
    (root / "requirements.lock").write_text(
        "".join(f"{line}\n" for line in lock.lines), encoding="utf-8"
    )
    return root
