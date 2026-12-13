"""The smoke run of a model image: a fit, then a predict on its artifact, through the contract.

The container is the one executors will start (no network, read-only root, a bind-mounted run
directory), the inputs are ``peyto.testing.make_inputs``, and the outputs are re-validated by the
same reader the worker uses.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from peyto.executor.port import (
    ExecutorUnavailable,
    ImageRef,
    RunFailed,
    RunOutcome,
    RunStatus,
)
from peyto.executor.rundir import StagedInputs, materialize, new_launch_id, out_dir, read_outcome
from peyto.executor.rundir import stage_inputs as stage
from peyto.images.process import Runner
from peyto.images.sandbox import RUNNER_GID, RUNNER_UID, RUNNER_USER, Mount, sandbox_command
from peyto.registry.port import FetchedArtifact
from peyto.runner.contract import Op, Role, RunRequest
from peyto.testing import make_inputs

__all__ = ["SmokeFailed", "smoke_run"]

CONTAINER_RUN_DIR = "/run"
SMOKE_QUANTILES = (0.5,)
LOG_TAIL_CHARS = 1500
ARTIFACT_ID = "smoke-artifact"


class SmokeFailed(RuntimeError):
    """The image did not fit or predict through the runner contract."""


def _container_user(run_dir: Path) -> str:
    """The user the container runs as, never root.

    The host user owns the temporary run directory, so it can write ``out`` on Linux and macOS.
    When the build itself runs as root (CI), the container uses the runner user instead and the
    run directory is handed over to it.
    """
    if os.getuid() != 0:
        return f"{os.getuid()}:{os.getgid()}"
    for directory, _, files in os.walk(run_dir):
        os.chown(directory, RUNNER_UID, RUNNER_GID)
        for name in files:
            os.chown(Path(directory, name), RUNNER_UID, RUNNER_GID)
    return RUNNER_USER


def _launch(
    run: Runner, image: ImageRef, runs_root: Path, staged: StagedInputs, request: RunRequest
) -> RunOutcome:
    launch_id = new_launch_id()
    run_dir = materialize(staged, runs_root, request, launch_id)
    mounts = (
        Mount(run_dir / "in", f"{CONTAINER_RUN_DIR}/in", read_only=True),
        Mount(out_dir(run_dir, launch_id), f"{CONTAINER_RUN_DIR}/launches/{launch_id}/out"),
    )
    command = ["run", "--dir", CONTAINER_RUN_DIR, "--launch", launch_id]
    user = _container_user(run_dir)
    done = run(sandbox_command(image, command, user=user, mounts=mounts))
    try:
        return read_outcome(run_dir, launch_id, RunStatus("exited", done.returncode))
    except (RunFailed, ExecutorUnavailable) as exc:
        tail = done.stderr.strip()[-LOG_TAIL_CHARS:]
        raise SmokeFailed(
            f"smoke {request.op} failed: {exc}" + (f"\n{tail}" if tail else "")
        ) from exc


def smoke_run(
    run: Runner,
    image: ImageRef,
    description: Mapping[str, Any],
    *,
    params: Mapping[str, Any],
    workdir: Path,
) -> tuple[str, ...] | None:
    """Fit, then predict, in ``image``; return the image's installed requirements.

    Args:
        run: Runs ``docker``.
        image: The pushed image, pinned by digest.
        description: The image's own ``describe`` output (plugin name and version).
        params: Plugin params for the fit; the defaults of the params schema when empty.
        workdir: An empty directory for the run directories.

    Raises:
        SmokeFailed: If the fit or the predict fails or writes an invalid output.
    """
    inputs = make_inputs()
    runs_root = workdir / "runs"

    def request(op: Op, role: Role, key: str, artifact_id: str | None) -> RunRequest:
        return RunRequest(
            op=op,
            role=role,
            run_key=key,
            model_identity=f"img:sha256:{image.digest}",
            plugin=str(description["name"]),
            plugin_version=str(description["version"]),
            params=dict(params),
            seed=0,
            quantiles=SMOKE_QUANTILES,
            origin=inputs.origin,
            targets=inputs.targets,
            steps_ahead=inputs.steps_ahead,
            tz=inputs.tz,
            artifact_id=artifact_id,
        )

    staged = stage(runs_root, history=inputs.history, future=inputs.future, static=inputs.static)
    fitted = _launch(run, image, runs_root, staged, request("fit", "train", "smoke-fit", None))
    if fitted.artifact_dir is None or fitted.artifact is None:
        raise SmokeFailed("smoke fit wrote no artifact")
    artifact = FetchedArtifact(fitted.artifact_dir, fitted.artifact, ARTIFACT_ID)
    staged = stage(
        runs_root,
        history=inputs.history,
        future=inputs.future,
        static=inputs.static,
        artifact=artifact,
    )
    _launch(
        run, image, runs_root, staged, request("predict", "predict", "smoke-predict", ARTIFACT_ID)
    )
    return fitted.requirements
