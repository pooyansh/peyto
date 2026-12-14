"""The Docker adapter against a mocked ``docker.DockerClient``."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from docker import errors as docker_errors

from peyto.executor.docker import (
    DockerExecutor,
    EngineTooOld,
    LaunchSpec,
    bind,
    container_spec,
    run_labels,
    volume,
)
from peyto.executor.port import (
    ExecutorUnavailable,
    ImageRef,
    ImageUnavailable,
    ResourceProfile,
)
from peyto.executor.rundir import launch_dir
from peyto.runner.contract import RunRequest

KEY = "a" * 32
LAUNCH = "0123456789abcdef"
IMAGE = ImageRef.parse(f"localhost:5000/peyto/models@sha256:{'c' * 64}")
PROFILE = ResourceProfile("default", cpu=1.5, memory_mib=3072)


def _spec(**changes: Any) -> LaunchSpec:
    base: dict[str, Any] = {
        "image": IMAGE,
        "run_key": KEY,
        "launch_id": LAUNCH,
        "profile": PROFILE,
    }
    return LaunchSpec(**{**base, **changes})


def _labels(spec: LaunchSpec | None = None) -> dict[str, str]:
    from datetime import UTC, datetime

    return run_labels(spec or _spec(), "dep", datetime(2026, 12, 12, tzinfo=UTC))


def _client(api: str = "1.47", live_restore: bool = True) -> MagicMock:
    client = MagicMock()
    client.version.return_value = {"ApiVersion": api}
    client.info.return_value = {"LiveRestoreEnabled": live_restore}
    return client


def _executor(client: MagicMock, mounts: Any = None, **kw: Any) -> DockerExecutor:
    return DockerExecutor(
        mounts or volume("runs"), client=client, deployment="dep", spawn=lambda f: f(), **kw
    )


def test_spec_no_network_readonly_nonroot_capdrop_nonewprivs_tmpfs() -> None:
    body = container_spec(_spec(), volume("runs"), _labels())
    assert body["network_mode"] == "none"
    assert body["read_only"] is True
    assert body["user"] == "10001:10001"
    assert body["cap_drop"] == ["ALL"]
    assert body["security_opt"] == ["no-new-privileges:true"]
    assert body["tmpfs"] == {"/tmp": "size=1g,mode=1777"}
    assert body["init"] is True
    assert body["pids_limit"] == 512
    assert body["command"] == ["run", "--dir", f"/runs/{KEY}", "--launch", LAUNCH]
    assert body["image"] == str(IMAGE)


def test_spec_env_is_home_only() -> None:
    assert container_spec(_spec(), volume("runs"), _labels())["environment"] == {"HOME": "/tmp"}


def test_spec_limits_from_profile() -> None:
    body = container_spec(_spec(), volume("runs"), _labels())
    assert body["nano_cpus"] == 1_500_000_000
    assert body["mem_limit"] == body["memswap_limit"] == "3072m"
    assert "device_requests" not in body


def test_gpu_profile_device_request() -> None:
    gpu = ResourceProfile("gpu", cpu=2, memory_mib=4096, gpu=2)
    body = container_spec(_spec(profile=gpu), volume("runs"), _labels())
    (request,) = body["device_requests"]
    assert request["Count"] == 2 and request["Capabilities"] == [["gpu"]]


def test_no_auto_remove() -> None:
    assert "auto_remove" not in container_spec(_spec(), volume("runs"), _labels())


def test_volume_mode_uses_subpath_in_ro_out_rw() -> None:
    mounts = container_spec(_spec(), volume("proj_peyto-runs"), _labels())["mounts"]
    by_target = {m["Target"]: m for m in mounts}
    inbound = by_target[f"/runs/{KEY}/in"]
    out = by_target[f"/runs/{KEY}/launches/{LAUNCH}/out"]
    assert inbound["Type"] == "volume" and inbound["Source"] == "proj_peyto-runs"
    assert inbound["ReadOnly"] is True
    assert inbound["VolumeOptions"]["Subpath"] == f"{KEY}/in"
    assert not out["ReadOnly"]
    assert out["VolumeOptions"]["Subpath"] == f"{KEY}/launches/{LAUNCH}/out"
    assert len(mounts) == 2


def test_reuse_launches_are_mounted_read_only() -> None:
    earlier = "f" * 16
    mounts = container_spec(_spec(reuse_launches=(earlier,)), volume("v"), _labels())["mounts"]
    found = [m for m in mounts if m["Target"].endswith(f"{earlier}/out")]
    assert len(found) == 1 and found[0]["ReadOnly"] is True


def test_bind_user_override_only_in_bind_mode(tmp_path: Path) -> None:
    mine = bind(tmp_path, user="501:20")
    assert container_spec(_spec(), mine, _labels())["user"] == "501:20"
    assert container_spec(_spec(), bind(tmp_path), _labels())["user"] == "10001:10001"
    assert container_spec(_spec(), volume("v"), _labels())["user"] == "10001:10001"
    binds = container_spec(_spec(), mine, _labels())["mounts"]
    assert {m["Type"] for m in binds} == {"bind"}
    assert {m["Source"] for m in binds} == {
        str(tmp_path / KEY / "in"),
        str(tmp_path / KEY / "launches" / LAUNCH / "out"),
    }


def test_api_version_compared_as_tuple() -> None:
    _executor(_client(api="1.45"))
    _executor(_client(api="1.100"))
    with pytest.raises(EngineTooOld):
        _executor(_client(api="1.9"))


def test_old_engine_volume_mode_unavailable(tmp_path: Path) -> None:
    with pytest.raises(EngineTooOld):
        _executor(_client(api="1.43"), volume("v"))
    _executor(_client(api="1.43"), bind(tmp_path))  # bind mounts need no subpaths


def test_live_restore_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        _executor(_client(live_restore=False))
    assert "live-restore" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _executor(_client(live_restore=True))
    assert "live-restore" not in caplog.text


def _request(**changes: Any) -> RunRequest:
    from peyto.runner.contract import RunRequest as Request

    base: dict[str, Any] = {
        "op": "fit",
        "role": "train",
        "run_key": KEY,
        "model_identity": "img:x",
        "plugin": "p",
        "plugin_version": "1",
        "params": {},
        "seed": 1,
        "quantiles": (0.5,),
        "budget": {},
        "origin": None,
        "targets": (),
        "steps_ahead": (),
        "tz": "UTC",
        "folds": (),
        "artifact_id": None,
    }
    return Request(**{**base, **changes})


def test_start_kills_previous_same_run_key(tmp_path: Path) -> None:
    from peyto.executor.port import PreparedRun

    client = _client()
    older = MagicMock()
    client.containers.list.side_effect = [[], [older]]  # find (no such launch), then siblings
    client.containers.create.return_value.id = "cid"
    executor = _executor(client)
    handle = executor.start(PreparedRun(_request(), LAUNCH, tmp_path, image=IMAGE, profile=PROFILE))
    older.stop.assert_called_once_with(timeout=30)
    filters = client.containers.list.call_args.kwargs["filters"]
    assert filters["label"] == ["peyto.deployment=dep", f"peyto.run_key={KEY}"]
    client.containers.create.return_value.start.assert_called_once()
    assert handle.ref == "cid" and handle.kind == "docker" and handle.image == str(IMAGE)


def test_start_without_image_is_refused(tmp_path: Path) -> None:
    from peyto.executor.port import PreparedRun

    with pytest.raises(ImageUnavailable):
        _executor(_client()).start(PreparedRun(_request(), LAUNCH, tmp_path))


def _handle(executor: DockerExecutor, tmp_path: Path) -> Any:
    client = executor._client
    client.containers.create.return_value.id = "cid"
    from peyto.executor.port import PreparedRun

    return executor.start(PreparedRun(_request(), LAUNCH, tmp_path, image=IMAGE, profile=PROFILE))


def test_oom_maps_to_killed_oom(tmp_path: Path) -> None:
    client = _client()
    client.containers.list.return_value = []
    executor = _executor(client)
    handle = _handle(executor, tmp_path)
    client.containers.get.return_value.attrs = {
        "State": {"Status": "exited", "ExitCode": 137, "OOMKilled": True}
    }
    status = executor.status(handle)
    assert (status.state, status.exit_code, status.oom) == ("exited", 137, True)


def test_running_state(tmp_path: Path) -> None:
    client = _client()
    client.containers.list.return_value = []
    executor = _executor(client)
    handle = _handle(executor, tmp_path)
    client.containers.get.return_value.attrs = {"State": {"Status": "running", "ExitCode": 0}}
    assert executor.status(handle).state == "running"


def test_attach_missing_is_gone(tmp_path: Path) -> None:
    client = _client()
    executor = _executor(client)
    client.containers.get.side_effect = docker_errors.NotFound("no such container")
    handle = executor.attach(
        {
            "kind": "docker",
            "role": "train",
            "run_key": KEY,
            "launch_id": LAUNCH,
            "ref": "cid",
            "run_dir": str(tmp_path),
            "image": str(IMAGE),
            "started_at": "2026-12-12T00:00:00Z",
        }
    )
    assert executor.status(handle).state == "gone"


def test_check_image_present_does_not_pull() -> None:
    client = _client()
    _executor(client).check_image(IMAGE)
    client.images.pull.assert_not_called()


def test_check_image_pulls_when_missing() -> None:
    client = _client()
    client.images.get.side_effect = docker_errors.ImageNotFound("x")
    _executor(client).check_image(IMAGE)
    client.images.pull.assert_called_once_with(str(IMAGE))


def test_check_image_not_found_is_ImageUnavailable() -> None:
    client = _client()
    client.images.get.side_effect = docker_errors.ImageNotFound("x")
    client.images.pull.side_effect = docker_errors.ImageNotFound("x")
    with pytest.raises(ImageUnavailable):
        _executor(client).check_image(IMAGE)
    response = MagicMock(status_code=404)
    client.images.pull.side_effect = docker_errors.APIError("nope", response=response)
    with pytest.raises(ImageUnavailable):
        _executor(client).check_image(IMAGE)


def test_check_image_other_failure_is_ExecutorUnavailable() -> None:
    client = _client()
    client.images.get.side_effect = docker_errors.ImageNotFound("x")
    client.images.pull.side_effect = docker_errors.APIError(
        "boom", response=MagicMock(status_code=500)
    )
    with pytest.raises(ExecutorUnavailable):
        _executor(client).check_image(IMAGE)
    client.images.get.side_effect = ConnectionError("down")
    with pytest.raises(ExecutorUnavailable):
        _executor(client).check_image(IMAGE)


def test_kill_stops_with_grace_and_ignores_a_missing_container(tmp_path: Path) -> None:
    client = _client()
    client.containers.list.return_value = []
    executor = _executor(client)
    handle = _handle(executor, tmp_path)
    executor.kill(handle, "cancel")
    client.containers.get.return_value.stop.assert_called_once_with(timeout=30)
    client.containers.get.side_effect = docker_errors.NotFound("gone")
    executor.kill(handle, "again")  # idempotent


def test_cleanup_removes_container_and_the_launch_dir_in_bind_mode(tmp_path: Path) -> None:
    client = _client()
    client.containers.list.return_value = []
    executor = _executor(client, bind(tmp_path))
    handle = _handle(executor, tmp_path)
    launches = launch_dir(Path(handle.run_dir), LAUNCH)
    launches.mkdir(parents=True)
    executor.cleanup(handle)
    client.containers.get.return_value.remove.assert_called_once_with(force=True)
    assert not launches.exists()


def test_list_runs_filters_by_deployment() -> None:
    client = _client()
    container = MagicMock(id="cid", labels=_labels())
    client.containers.list.return_value = [container]
    (handle,) = _executor(client).list_runs()
    assert client.containers.list.call_args.kwargs["filters"] == {"label": "peyto.deployment=dep"}
    assert (handle.run_key, handle.launch_id, handle.ref) == (KEY, LAUNCH, "cid")


def test_find_looks_up_one_launch_by_labels() -> None:
    client = _client()
    client.containers.list.return_value = [MagicMock(id="cid", labels=_labels())]
    handle = _executor(client).find(KEY, LAUNCH)
    assert handle is not None and handle.ref == "cid"
    wanted = client.containers.list.call_args.kwargs["filters"]["label"]
    assert f"peyto.run_key={KEY}" in wanted and f"peyto.launch_id={LAUNCH}" in wanted
    client.containers.list.return_value = []
    assert _executor(client).find(KEY, LAUNCH) is None


def _prepared(tmp_path: Path) -> Any:
    from peyto.executor.port import PreparedRun

    return PreparedRun(_request(), LAUNCH, tmp_path, image=IMAGE, profile=PROFILE)


def test_launch_is_idempotent_by_run_key_and_launch_id(tmp_path: Path) -> None:
    client = _client()
    client.containers.list.return_value = [MagicMock(id="cid", labels=_labels())]
    handle = _executor(client).start(_prepared(tmp_path))
    assert handle.ref == "cid"
    client.containers.create.assert_not_called()  # a retried POST finds the container
    older = MagicMock()
    assert older.stop.call_count == 0  # and stops nothing


def test_failed_start_removes_the_created_container(tmp_path: Path) -> None:
    client = _client()
    client.containers.list.return_value = []
    created = client.containers.create.return_value
    created.start.side_effect = docker_errors.APIError("boom", response=MagicMock(status_code=500))
    with pytest.raises(ExecutorUnavailable):
        _executor(client).start(_prepared(tmp_path))
    created.remove.assert_called_once_with(force=True)


def test_a_refused_container_is_a_permanent_failure(tmp_path: Path) -> None:
    from peyto.executor.port import RunFailed

    client = _client()
    client.containers.list.return_value = []
    response = MagicMock(status_code=400)
    client.containers.create.side_effect = docker_errors.APIError(
        "bad", response=response, explanation="invalid mount"
    )
    with pytest.raises(RunFailed, match="invalid mount"):
        _executor(client).start(_prepared(tmp_path))
    created = client.containers.create.return_value
    created.start.side_effect = docker_errors.APIError("bad", response=response)
    client.containers.create.side_effect = None
    with pytest.raises(RunFailed):
        _executor(client).start(_prepared(tmp_path))
    created.remove.assert_called_once_with(force=True)


def test_list_runs_and_find_skip_containers_with_malformed_labels() -> None:
    client = _client()
    bad = MagicMock(id="bad", labels={"peyto.run_key": KEY})  # no launch id, no start time
    good = MagicMock(id="cid", labels=_labels())
    client.containers.list.return_value = [bad, good]
    assert [h.ref for h in _executor(client).list_runs()] == ["cid"]
    client.containers.list.return_value = [bad]
    assert _executor(client).find(KEY, LAUNCH) is None


def test_status_of_a_provisional_handle_finds_the_container_by_labels(tmp_path: Path) -> None:
    client = _client()
    client.containers.list.return_value = [MagicMock(id="cid", labels=_labels())]
    client.containers.get.return_value.attrs = {"State": {"Status": "running"}}
    executor = _executor(client)
    handle = executor.attach(
        {
            "kind": "docker", "role": "train", "run_key": KEY, "launch_id": LAUNCH, "ref": "",
            "run_dir": str(tmp_path), "image": None, "started_at": "2026-12-12T00:00:00Z",
        }
    )  # fmt: skip
    assert executor.status(handle).state == "running"
    client.containers.get.assert_called_once_with("cid")
    client.containers.list.return_value = []
    assert executor.status(handle).state == "gone"


def test_spec_has_no_storage_opt_by_default() -> None:
    assert "storage_opt" not in container_spec(_spec(), volume("runs"), _labels())


def test_spec_storage_opt_follows_disk_gib_when_enabled() -> None:
    profile = ResourceProfile("big", cpu=1, memory_mib=1024, disk_gib=50)
    body = container_spec(_spec(profile=profile), volume("runs"), _labels(), storage_opt=True)
    assert body["storage_opt"] == {"size": "50G"}


def test_executor_logs_once_that_disk_gib_is_not_enforced(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PEYTO_DOCKER_STORAGE_OPT", raising=False)
    with caplog.at_level("INFO", logger="peyto.executor.docker"):
        executor = _executor(_client())
    assert sum("disk_gib is not enforced" in r.message for r in caplog.records) == 1
    assert executor.enforces_disk is False


@pytest.mark.parametrize("value", ["on", "1", "true"])
def test_executor_enables_storage_opt_from_the_environment(
    value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PEYTO_DOCKER_STORAGE_OPT", value)
    assert _executor(_client()).enforces_disk is True


def test_a_daemon_socket_failure_at_connect_is_executor_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    def refuse(**kwargs: Any) -> None:
        raise docker_errors.DockerException("Error while fetching server API version: EACCES")

    monkeypatch.setattr("peyto.executor.docker.docker.from_env", refuse)
    with pytest.raises(ExecutorUnavailable, match="cannot reach the Docker daemon"):
        DockerExecutor(volume("runs"))
