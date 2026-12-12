"""Render a deployment for its target. Rendering is pure: the same config gives the same bytes."""

from __future__ import annotations

from pathlib import Path

from peyto.deploy.config import COMPOSE_TARGETS, PLANNED_TARGETS, DeployConfig
from peyto.deploy.render.aws import render_aws
from peyto.deploy.render.compose import render_compose

__all__ = ["DEFAULT_OUT", "RenderError", "default_out", "render", "write_rendered"]

DEFAULT_OUT = "build/deploy"  # git-ignored


class RenderError(Exception):
    """The target has no renderer (yet)."""


def default_out(config: DeployConfig) -> str:
    """Output folder, relative to the repository root."""
    return f"{DEFAULT_OUT}/{config.name}"


def render(
    config: DeployConfig, out_rel: str | None = None, *, repo_env: bool = False
) -> dict[str, str]:
    """File name -> content for ``config``'s target.

    Args:
        config: The deployment.
        out_rel: Where the files will be written, as the compose command should name it
            (relative to the repository root, or absolute). Default ``build/deploy/<name>``.
        repo_env: The repository has a ``.env`` (the CLI checks; rendering never reads disk).
            Compose targets then name it before ``peyto.env``.

    Returns:
        File name to file content.

    Raises:
        RenderError: The target has no renderer yet.
    """
    out = out_rel or default_out(config)
    if config.target in COMPOSE_TARGETS:
        return render_compose(config, out, repo_env=repo_env)
    if config.target == "aws":
        return render_aws(config)
    if config.target in PLANNED_TARGETS:
        raise RenderError(
            f"target {config.target} is planned (I-41) and has no renderer yet; "
            "v0 deploys compose, compose-cloud or aws"
        )
    raise RenderError(f"no renderer for target {config.target!r} yet")


def write_rendered(files: dict[str, str], out_dir: Path) -> list[Path]:
    """Write every rendered file into ``out_dir`` (created if needed)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in sorted(files.items()):
        path = out_dir / name
        path.write_text(text)
        written.append(path)
    return written
