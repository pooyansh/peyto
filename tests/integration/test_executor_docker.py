"""Model runs in real containers through ``DockerExecutor`` (bind mode), on Docker Desktop.

Opt in with ``PEYTO_TEST_DOCKER_BUILD=1 PEYTO_TEST_DOCKER_EXECUTOR=1`` and run it alone: it builds
the base image and the ``needs_extra_dep`` model image, pushes both to a local registry, and runs
containers from them. Volume mode (what the launcher uses) is covered by
``scripts/compose_smoke.py --plugin needs_extra_dep`` on the dev-docker stack, because a host
process cannot write into a named volume on macOS.
"""

from __future__ import annotations

import contextlib
import os
import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from api_fixtures import api_dsn, api_settings  # noqa: F401
from registry_fixture import local_registry  # noqa: F401
from test_image_build import _run, api_url, plugin_venv  # noqa: F401

from peyto.executor.docker import DockerExecutor, bind
from peyto.executor.port import (
    DEFAULT_PROFILE,
    ImageRef,
    PreparedRun,
    RunHandle,
    wait_for,
)
from peyto.executor.rundir import materialize, new_launch_id, stage_inputs
from peyto.jobqueue.client import LeaseLost
from peyto.registry.port import FetchedArtifact
from peyto.runner.contract import Fold, RunRequest
from peyto.testing import make_inputs

pytestmark = [pytest.mark.integration, pytest.mark.docker_build, pytest.mark.docker_executor]

ROOT = Path(__file__).resolve().parents[2]
PLUGIN = "needs_extra_dep"
WAIT_SECONDS = 180.0
KILL_SECONDS = 40.0
SECRET_NAME = re.compile(r"DSN|PASSWORD|SECRET|TOKEN", re.IGNORECASE)
_BUILT: dict[str, ImageRef] = {}


@pytest.fixture
def model_image(request: pytest.FixtureRequest) -> ImageRef:
    """The ``needs_extra_dep`` image, built and pushed once for the whole module."""
    if "ref" not in _BUILT:
        registry = request.getfixturevalue("local_registry")
        api, key_file = request.getfixturevalue("api_url")
        venv = request.getfixturevalue("plugin_venv")
        cli = str(venv / "bin" / "peyto-model")
        base = _run([cli, "base", "build", "--repository", f"{registry}/peyto/base"], cwd=ROOT)
        build = [cli, "image", "build", "--plugin", PLUGIN, "--base", base.strip().splitlines()[-1]]
        build += ["--repository", f"{registry}/peyto/models", "--api", api]
        build += ["--key-file", str(key_file)]
        _BUILT["ref"] = ImageRef.parse(_run(build).strip().splitlines()[-1])
    return _BUILT["ref"]


@pytest.fixture
def runs_dir(tmp_path: Path) -> Path:
    path = tmp_path / "runs"
    path.mkdir(mode=0o755)
    return path


def _executor(runs_dir: Path) -> DockerExecutor:
    user = f"{os.getuid()}:{os.getgid()}"
    return DockerExecutor(bind(runs_dir, user=user), deployment=f"test-{uuid.uuid4().hex[:8]}")


def _request(op: str, role: str, artifact_id: str | None = None, **extra: Any) -> RunRequest:
    inputs = make_inputs()
    fields: dict[str, Any] = {
        "op": op,
        "role": role,
        "run_key": uuid.uuid4().hex,
        "model_identity": "img:test",
        "plugin": PLUGIN,
        "plugin_version": "0.1.0",
        "params": {},
        "seed": 0,
        "quantiles": (0.5,),
        "origin": inputs.origin,
        "targets": inputs.targets,
        "steps_ahead": inputs.steps_ahead,
        "tz": inputs.tz,
        "artifact_id": artifact_id,
    }
    return RunRequest(**{**fields, **extra})


def _prepare(
    runs_dir: Path, image: ImageRef, request: RunRequest, artifact: FetchedArtifact | None = None
) -> PreparedRun:
    inputs = make_inputs()
    staged = stage_inputs(runs_dir, history=inputs.history, artifact=artifact)
    launch = new_launch_id()
    run_dir = materialize(staged, runs_dir, request, launch)
    return PreparedRun(request, launch, run_dir, image=image, profile=DEFAULT_PROFILE)


def _until_exited(executor: DockerExecutor, handle: RunHandle) -> None:
    deadline = time.monotonic() + WAIT_SECONDS
    while executor.status(handle).state == "running":
        assert time.monotonic() < deadline, "the container did not finish"
        time.sleep(0.5)


def _fit_and_predict(executor: DockerExecutor, runs_dir: Path, image: ImageRef) -> Any:
    fit = executor.start(_prepare(runs_dir, image, _request("fit", "train")))
    _until_exited(executor, fit)
    fitted = executor.result(fit)
    assert fitted.artifact is not None and fitted.artifact_dir is not None
    artifact = FetchedArtifact(fitted.artifact_dir, fitted.artifact, "a:1:x")
    predict = _request("predict", "predict", "a:1:x")
    handle = executor.start(_prepare(runs_dir, image, predict, artifact))
    _until_exited(executor, handle)
    return fit, handle, executor.result(handle)


def test_fit_and_predict_in_container(model_image: ImageRef, runs_dir: Path) -> None:
    executor = _executor(runs_dir)
    fit, predict, outcome = _fit_and_predict(executor, runs_dir, model_image)
    assert outcome.forecast is not None and outcome.forecast.table.num_rows > 0
    assert executor.status(predict).exit_code == 0
    executor.cleanup(fit)
    executor.cleanup(predict)


def test_container_is_isolated(model_image: ImageRef, runs_dir: Path) -> None:
    executor = _executor(runs_dir)
    handle = executor.start(_prepare(runs_dir, model_image, _request("fit", "train")))
    _until_exited(executor, handle)
    container = executor._client.containers.get(handle.ref)  # the finished container is kept
    host = container.attrs["HostConfig"]
    assert host["NetworkMode"] == "none"
    assert host["ReadonlyRootfs"] is True
    assert host["CapDrop"] == ["ALL"]
    assert "no-new-privileges:true" in host["SecurityOpt"]
    environment = dict(item.split("=", 1) for item in container.attrs["Config"]["Env"])
    assert not [name for name in environment if SECRET_NAME.search(name)]
    assert environment["HOME"] == "/tmp"
    labels = container.labels
    assert labels["peyto.run_key"] == handle.run_key and labels["peyto.launch_id"]
    executor.cleanup(handle)
    assert executor.status(handle).state == "gone"


def test_detach_and_attach_new_executor_instance(model_image: ImageRef, runs_dir: Path) -> None:
    first = _executor(runs_dir)
    handle = first.start(_prepare(runs_dir, model_image, _request("fit", "train")))
    persisted = handle.to_json()  # what the run manifest holds
    second = DockerExecutor(
        bind(runs_dir, user=f"{os.getuid()}:{os.getgid()}"), deployment="other-process"
    )
    adopted = second.attach(persisted)  # a new process: no memory of the launch
    _until_exited(second, adopted)
    outcome = second.result(adopted)
    assert outcome.artifact is not None
    second.cleanup(adopted)


def test_kill_on_confirmed_cancel(model_image: ImageRef, runs_dir: Path) -> None:
    executor = _executor(runs_dir)
    ds = sorted(set(make_inputs().history["ds"].to_pylist()))
    folds = tuple(Fold(o, (ds[ds.index(o) + 1],), (1,)) for o in ds[-40:-5])
    request = _request("folds", "candidate", folds=folds, origin=None, targets=(), steps_ahead=())
    handle = executor.start(_prepare(runs_dir, model_image, request))

    def lose_lease() -> None:
        raise LeaseLost("job cancelled")

    with contextlib.suppress(LeaseLost):  # raised when the run was still going and was killed
        wait_for(
            executor, handle, check=lose_lease, detaching=None,
            confirm_ended=lambda: True, wall_seconds=60, poll_seconds=0.1,
        )  # fmt: skip
    deadline = time.monotonic() + KILL_SECONDS
    while executor.status(handle).state == "running":
        assert time.monotonic() < deadline, "the container survived the kill"
        time.sleep(0.5)
    assert datetime.now(UTC) > handle.started_at
    executor.cleanup(handle)
