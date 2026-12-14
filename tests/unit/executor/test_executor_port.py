"""The executor port: image references, handles and the wait loop."""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import pytest
from fakes import EXITED, GONE, NOW, RUNNING, FakeClock, FakeExecutor, make_handle

from peyto.executor.port import (
    Detached,
    ExecutorUnavailable,
    ImageRef,
    ResourceProfile,
    RunHandle,
    RunStatus,
    RunTimedOut,
    wait_for,
)
from peyto.jobqueue.client import LeaseLost

DIGEST = "ab" * 32
WALL = 3600


def _lost() -> None:
    raise LeaseLost("lost")


def _noop() -> None:
    return None


def _unknown() -> bool | None:
    return None


def _wait(
    executor: FakeExecutor,
    clock: FakeClock,
    *,
    check: Callable[[], None] = _noop,
    detaching: threading.Event | None = None,
    confirm: Callable[[], bool | None] = _unknown,
    handle: RunHandle | None = None,
) -> RunStatus:
    return wait_for(
        executor,
        handle or make_handle(),
        check=check,
        detaching=detaching,
        confirm_ended=confirm,
        wall_seconds=WALL,
        poll_seconds=5,
        clock=clock,
        sleep=clock.sleep,
    )


def test_wait_returns_when_exited() -> None:
    clock = FakeClock()
    executor = FakeExecutor([RUNNING, RUNNING, EXITED])
    status = _wait(executor, clock)
    assert status.state == "exited" and executor.polls == 3
    assert clock.sleeps == [5, 5]


def test_wait_calls_check_every_poll() -> None:
    clock = FakeClock()
    calls: list[int] = []
    _wait(FakeExecutor([RUNNING, RUNNING, EXITED]), clock, check=lambda: calls.append(1))
    assert len(calls) == 2


def test_wait_lease_lost_kills_only_when_job_ended() -> None:
    executor = FakeExecutor([RUNNING])
    with pytest.raises(LeaseLost):
        _wait(executor, FakeClock(), check=_lost, confirm=lambda: True)
    assert [reason for _, reason in executor.kills] == ["job ended"]


def test_wait_lease_lost_job_still_live_no_kill() -> None:
    executor = FakeExecutor([RUNNING])
    with pytest.raises(LeaseLost):
        _wait(executor, FakeClock(), check=_lost, confirm=lambda: False)
    assert executor.kills == []


def test_wait_lease_lost_db_unreachable_no_kill() -> None:
    executor = FakeExecutor([RUNNING])
    with pytest.raises(LeaseLost):
        _wait(executor, FakeClock(), check=_lost, confirm=lambda: None)
    assert executor.kills == []


def test_wait_detaching_never_kills() -> None:
    executor = FakeExecutor([RUNNING])
    detaching = threading.Event()
    detaching.set()

    def never() -> bool:
        raise AssertionError("must not confirm when detaching")

    with pytest.raises(Detached):
        _wait(executor, FakeClock(), check=_lost, detaching=detaching, confirm=never)
    assert executor.kills == []


def test_wall_time_measured_from_started_at() -> None:
    executor = FakeExecutor([RUNNING])
    handle = make_handle(started_at=NOW - timedelta(hours=2))
    with pytest.raises(RunTimedOut, match="timed out after 3600"):
        _wait(executor, FakeClock(), handle=handle)
    assert executor.polls == 1
    assert [reason for _, reason in executor.kills] == ["wall time exceeded"]


def test_wall_time_has_a_grace_period() -> None:
    executor = FakeExecutor([RUNNING, EXITED])
    handle = make_handle(started_at=NOW - timedelta(seconds=WALL + 30))
    assert _wait(executor, FakeClock(), handle=handle).state == "exited"
    assert executor.kills == []


def test_wait_gone_raises_executor_unavailable() -> None:
    with pytest.raises(ExecutorUnavailable):
        _wait(FakeExecutor([GONE]), FakeClock())


@pytest.mark.parametrize(
    "text",
    [
        f"peyto/models@sha256:{DIGEST}",
        f"models@sha256:{DIGEST}",
        "localhost:5000/peyto/models:latest",
        "localhost:5000/peyto/models",
        f"localhost:5000/peyto/models@sha256:{'ab' * 31}",
        f"localhost:5000/Peyto/Models@sha256:{DIGEST}",
    ],
)
def test_imageref_rejects(text: str) -> None:
    with pytest.raises(ValueError):
        ImageRef.parse(text)


def test_imageref_requires_registry_host() -> None:
    with pytest.raises(ValueError, match="registry host"):
        ImageRef.parse(f"peyto/models@sha256:{DIGEST}")


@pytest.mark.parametrize(
    "text",
    [
        f"localhost:5000/peyto/models@sha256:{DIGEST}",
        f"123.dkr.ecr.ca-central-1.amazonaws.com/x/models@sha256:{DIGEST}",
    ],
)
def test_imageref_accepts_qualified_digest_refs(text: str) -> None:
    ref = ImageRef.parse(text)
    assert str(ref) == text
    assert ref.digest == DIGEST
    assert ref.repository == text.split("@")[0]


def test_imageref_refuses_tags() -> None:
    with pytest.raises(ValueError, match="digest"):
        ImageRef.parse("localhost:5000/peyto/models:v1")


def test_handle_json_roundtrip() -> None:
    handle = make_handle()
    assert RunHandle.from_json(handle.to_json()) == handle


def test_gpu_profile_is_isolated() -> None:
    assert ResourceProfile("gpu", cpu=4, memory_mib=8192, gpu=1).isolated is True


def test_profile_rejects_non_positive_limits() -> None:
    with pytest.raises(ValueError):
        ResourceProfile("bad", cpu=0, memory_mib=1)


def test_build_executor_knows_the_container_backends(tmp_path: Path) -> None:
    from peyto.executor import build_executor, is_detachable
    from peyto.executor.launcher_client import LauncherExecutor

    built = build_executor(
        {
            "PEYTO_EXECUTOR": "launcher",
            "PEYTO_LAUNCHER_URL": "http://model-launcher:8090",
            "PEYTO_RUNS_DIR": str(tmp_path),
        }
    )
    assert isinstance(built, LauncherExecutor)
    assert is_detachable("launcher") and is_detachable("docker") and not is_detachable("inprocess")
    with pytest.raises(ValueError, match="PEYTO_LAUNCHER_URL"):
        build_executor({"PEYTO_EXECUTOR": "launcher"})
    with pytest.raises(ValueError, match="PEYTO_RUNS_DIR"):
        build_executor({"PEYTO_EXECUTOR": "docker"})


def test_build_executor_builds_ecs_from_its_settings(tmp_path: Path) -> None:
    from peyto.executor import BACKENDS, build_executor, is_detachable
    from peyto.executor.ecs import EcsExecutor

    env = {
        "PEYTO_EXECUTOR": "ecs",
        "PEYTO_ECS_CLUSTER": "c",
        "PEYTO_ECS_SUBNETS": "subnet-a",
        "PEYTO_ECS_SECURITY_GROUP": "sg-1",
        "PEYTO_ECS_EXECUTION_ROLE_ARN": "arn:aws:iam::123456789012:role/x",
        "PEYTO_ECS_EFS_ID": "fs-1",
        "PEYTO_ECS_LOG_GROUP": "/g",
        "PEYTO_ECS_REGION": "eu-west-1",
        "PEYTO_RUNS_DIR": str(tmp_path),
    }
    assert isinstance(build_executor(env), EcsExecutor)
    assert "ecs" in BACKENDS and is_detachable("ecs")
    with pytest.raises(ValueError, match="PEYTO_ECS_CLUSTER"):
        build_executor({"PEYTO_EXECUTOR": "ecs"})


def test_runs_root_for_uses_the_executors_image_subdirectory(tmp_path: Path) -> None:
    from peyto.executor.rundir import runs_root_for

    image = ImageRef.parse(f"reg.example/x@sha256:{'d' * 64}")

    class PerImage:
        def image_subdir(self, image: ImageRef) -> str:
            return image.digest[:12]

    assert runs_root_for(PerImage(), tmp_path, image) == tmp_path / ("d" * 12)
    assert runs_root_for(PerImage(), tmp_path, None) == tmp_path
    assert runs_root_for(object(), tmp_path, image) == tmp_path
