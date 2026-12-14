"""The ECS adapter against botocore ``Stubber`` clients (no network, fake credentials)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import boto3
import pytest
from botocore.stub import Stubber

from peyto.executor.ecs import (
    AP_POLLS,
    FARGATE_MEMORY,
    EcsExecutor,
    EcsSettings,
    fargate_size,
    task_definition_body,
)
from peyto.executor.port import (
    ExecutorUnavailable,
    ImageRef,
    ImageUnavailable,
    LaunchSpec,
    ResourceProfile,
    RunFailed,
    RunHandle,
)

KEY = "a" * 32
LAUNCH = "0123456789abcdef"
DIGEST = "c" * 64
D12 = "c" * 12
IMAGE = ImageRef.parse(f"123456789012.dkr.ecr.eu-west-1.amazonaws.com/demo/models@sha256:{DIGEST}")
PROFILE = ResourceProfile("default", cpu=1.0, memory_mib=3072, disk_gib=30)
CLUSTER = "demo-cluster"
TASK_ARN = f"arn:aws:ecs:eu-west-1:123456789012:task/{CLUSTER}/t1"
AP_ID = "fsap-0123456789abcdef0"
FAMILY = f"demo-model-{D12}"
DEF_ARN = f"arn:aws:ecs:eu-west-1:123456789012:task-definition/{FAMILY}:1"


@pytest.fixture(autouse=True)
def _fake_aws(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAFAKE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-1")


def _settings(tmp_path: Path) -> EcsSettings:
    return EcsSettings(
        cluster=CLUSTER,
        subnets=("subnet-a", "subnet-b"),
        security_group="sg-models",
        execution_role_arn="arn:aws:iam::123456789012:role/demo-model-execution",
        efs_id="fs-0123",
        log_group="/peyto/demo/models",
        region="eu-west-1",
        deployment="demo",
        runs_dir=tmp_path / "runs",
    )


class Rig:
    """An executor over three stubbed clients that records every call's arguments."""

    def __init__(self, tmp_path: Path) -> None:
        self.settings = _settings(tmp_path)
        self.ecs = boto3.client("ecs", region_name="eu-west-1")
        self.efs = boto3.client("efs", region_name="eu-west-1")
        self.ecr = boto3.client("ecr", region_name="eu-west-1")
        self.calls: list[tuple[str, dict[str, Any]]] = []
        for client in (self.ecs, self.efs, self.ecr):
            client.meta.events.register("provide-client-params.*.*", self._record)
        self.stubs = {
            n: Stubber(c) for n, c in (("ecs", self.ecs), ("efs", self.efs), ("ecr", self.ecr))
        }
        for stub in self.stubs.values():
            stub.activate()
        self.executor = EcsExecutor(
            self.settings, ecs=self.ecs, efs=self.efs, ecr=self.ecr, sleep=lambda _seconds: None
        )

    def _record(self, params: dict[str, Any], model: Any, **_: Any) -> None:
        self.calls.append((model.name, params))

    def params(self, operation: str) -> list[dict[str, Any]]:
        return [p for name, p in self.calls if name == operation]

    def done(self) -> None:
        for stub in self.stubs.values():
            stub.assert_no_pending_responses()


@pytest.fixture
def rig(tmp_path: Path) -> Iterator[Rig]:
    made = Rig(tmp_path)
    yield made
    made.done()


def _tags(**extra: str) -> list[dict[str, str]]:
    base = {
        "peyto:deployment": "demo",
        "peyto:run_key": KEY,
        "peyto:launch_id": LAUNCH,
        "peyto:role": "train",
        "peyto:image": D12,
        "peyto:started_at": datetime(2026, 12, 12, tzinfo=UTC).isoformat(),
        **extra,
    }
    return [{"key": k, "value": v} for k, v in base.items()]


def _task(status: str = "RUNNING", **fields: Any) -> dict[str, Any]:
    return {"taskArn": TASK_ARN, "lastStatus": status, "tags": _tags(), **fields}


def _spec(**changes: Any) -> LaunchSpec:
    base: dict[str, Any] = {
        "image": IMAGE,
        "run_key": KEY,
        "launch_id": LAUNCH,
        "profile": PROFILE,
        "job_id": "42",
        "queue": "experiment",
    }
    return LaunchSpec(**{**base, **changes})


def _handle(**changes: Any) -> RunHandle:
    base: dict[str, Any] = {
        "kind": "ecs",
        "role": "train",
        "run_key": KEY,
        "launch_id": LAUNCH,
        "ref": TASK_ARN,
        "run_dir": "/runs/x",
        "image": None,
        "started_at": datetime(2026, 12, 12, tzinfo=UTC),
        "queue": None,
    }
    return RunHandle(**{**base, **changes})


def _no_task_yet(rig: Rig) -> None:
    """``find`` sees nothing: an empty RUNNING listing and an empty STOPPED listing."""
    for _ in range(2):
        rig.stubs["ecs"].add_response("list_tasks", {"taskArns": []})


def _image_found(rig: Rig) -> None:
    rig.stubs["ecr"].add_response("describe_images", {"imageDetails": []})


def _access_point_exists(rig: Rig) -> None:
    point = {
        "AccessPointId": AP_ID,
        "LifeCycleState": "available",
        "Tags": [
            {"Key": "peyto:image", "Value": D12},
            {"Key": "peyto:deployment", "Value": "demo"},
        ],
    }
    rig.stubs["efs"].add_response("describe_access_points", {"AccessPoints": [point]})


def _definition_registered(rig: Rig) -> None:
    rig.stubs["ecs"].add_client_error(
        "describe_task_definition", "ClientException", "Unable to describe task definition."
    )
    rig.stubs["ecs"].add_response(
        "register_task_definition", {"taskDefinition": {"taskDefinitionArn": DEF_ARN}}
    )


def _ready_to_run_task(rig: Rig) -> None:
    """Everything ``launch`` asks before ``run_task`` (a fresh digest)."""
    _no_task_yet(rig)
    rig.stubs["ecs"].add_response("list_tasks", {"taskArns": []})  # siblings: RUNNING only
    _image_found(rig)
    rig.stubs["efs"].add_response("describe_access_points", {"AccessPoints": []})
    rig.stubs["efs"].add_response(
        "create_access_point", {"AccessPointId": AP_ID, "LifeCycleState": "available"}
    )
    _definition_registered(rig)


def test_task_definition_arm64_no_task_role_no_secrets_readonly_nonroot_tmp_volume(
    tmp_path: Path,
) -> None:
    body = task_definition_body(_settings(tmp_path), IMAGE, AP_ID)

    assert body["runtimePlatform"] == {"cpuArchitecture": "ARM64", "operatingSystemFamily": "LINUX"}
    assert body["requiresCompatibilities"] == ["FARGATE"]
    assert body["networkMode"] == "awsvpc"
    assert body["family"] == FAMILY
    assert "taskRoleArn" not in body
    assert body["executionRoleArn"].endswith("demo-model-execution")
    box = body["containerDefinitions"][0]
    assert box["name"] == "model"
    assert box["image"] == str(IMAGE)
    assert box["readonlyRootFilesystem"] is True
    assert box["user"] == "10001"
    assert box["linuxParameters"] == {"capabilities": {"drop": ["ALL"]}, "initProcessEnabled": True}
    assert box["environment"] == [{"name": "HOME", "value": "/tmp"}]
    assert "secrets" not in box
    assert {m["containerPath"] for m in box["mountPoints"]} == {"/tmp", "/runs"}
    assert box["logConfiguration"]["options"]["awslogs-group"] == "/peyto/demo/models"
    volumes = {v["name"]: v for v in body["volumes"]}
    assert volumes["tmp"] == {"name": "tmp"}  # task storage, not EFS
    efs = volumes["runs"]["efsVolumeConfiguration"]
    assert efs["transitEncryption"] == "ENABLED"
    assert efs["authorizationConfig"] == {"accessPointId": AP_ID, "iam": "DISABLED"}


def test_registers_once_per_digest(rig: Rig) -> None:
    _ready_to_run_task(rig)
    rig.stubs["ecs"].add_response("run_task", {"tasks": [{"taskArn": TASK_ARN}]})
    rig.executor.launch(_spec())

    # a second launch of the same image reuses the definition and the access point
    _no_task_yet(rig)
    rig.stubs["ecs"].add_response("list_tasks", {"taskArns": []})
    _image_found(rig)
    rig.stubs["ecs"].add_response("run_task", {"tasks": [{"taskArn": TASK_ARN}]})
    rig.executor.launch(_spec(launch_id="f" * 16))

    assert len(rig.params("RegisterTaskDefinition")) == 1
    assert len(rig.params("CreateAccessPoint")) == 1
    assert len(rig.params("RunTask")) == 2


def test_existing_definition_with_the_same_template_is_reused(rig: Rig) -> None:
    body = task_definition_body(rig.settings, IMAGE, AP_ID)
    del body["tags"]  # a describe answer carries no tags
    _access_point_exists(rig)
    rig.stubs["ecs"].add_response(
        "describe_task_definition",
        {"taskDefinition": {**body, "taskDefinitionArn": DEF_ARN, "status": "ACTIVE"}},
    )

    assert rig.executor._task_definition(IMAGE) == DEF_ARN
    assert rig.params("RegisterTaskDefinition") == []


def test_access_point_per_digest_created_once(rig: Rig) -> None:
    rig.stubs["efs"].add_response("describe_access_points", {"AccessPoints": []})
    rig.stubs["efs"].add_response(
        "create_access_point", {"AccessPointId": AP_ID, "LifeCycleState": "available"}
    )

    assert rig.executor._access_point(D12) == AP_ID
    assert rig.executor._access_point(D12) == AP_ID  # cached: no second API call

    (made,) = rig.params("CreateAccessPoint")
    assert made["RootDirectory"]["Path"] == f"/runs/{D12}"
    assert made["RootDirectory"]["CreationInfo"] == {
        "OwnerUid": 10001,
        "OwnerGid": 10001,
        "Permissions": "0750",
    }
    assert made["PosixUser"] == {"Uid": 10001, "Gid": 10001}
    assert {"Key": "peyto:deployment", "Value": "demo"} in made["Tags"]
    assert {"Key": "peyto:image", "Value": D12} in made["Tags"]


def test_access_point_of_another_deployment_is_not_reused(rig: Rig) -> None:
    other = {
        "AccessPointId": "fsap-other",
        "Tags": [
            {"Key": "peyto:image", "Value": D12},
            {"Key": "peyto:deployment", "Value": "someone-else"},
        ],
    }
    rig.stubs["efs"].add_response("describe_access_points", {"AccessPoints": [other]})
    rig.stubs["efs"].add_response(
        "create_access_point", {"AccessPointId": AP_ID, "LifeCycleState": "available"}
    )

    assert rig.executor._access_point(D12) == AP_ID


def test_run_task_models_subnets_sg_no_public_ip_tags_include_queue(rig: Rig) -> None:
    _ready_to_run_task(rig)
    rig.stubs["ecs"].add_response("run_task", {"tasks": [{"taskArn": TASK_ARN}]})

    handle = rig.executor.launch(_spec())

    (call,) = rig.params("RunTask")
    network = call["networkConfiguration"]["awsvpcConfiguration"]
    assert network == {
        "subnets": ["subnet-a", "subnet-b"],
        "securityGroups": ["sg-models"],
        "assignPublicIp": "DISABLED",
    }
    assert call["startedBy"] == "peyto-demo"
    assert call["enableExecuteCommand"] is False
    assert call["launchType"] == "FARGATE"
    assert call["taskDefinition"] == DEF_ARN
    tags = {t["key"]: t["value"] for t in call["tags"]}
    assert tags["peyto:run_key"] == KEY
    assert tags["peyto:launch_id"] == LAUNCH
    assert tags["peyto:job"] == "42"
    assert tags["peyto:queue"] == "experiment"
    assert tags["peyto:deployment"] == "demo"
    (container,) = call["overrides"]["containerOverrides"]
    assert container["command"] == ["run", "--dir", f"/runs/{KEY}", "--launch", LAUNCH]
    assert handle.ref == TASK_ARN
    assert handle.kind == "ecs"
    assert Path(handle.run_dir) == rig.settings.runs_dir / D12 / KEY


def test_profile_overrides_cpu_memory_storage(rig: Rig) -> None:
    _ready_to_run_task(rig)
    rig.stubs["ecs"].add_response("run_task", {"tasks": [{"taskArn": TASK_ARN}]})

    rig.executor.launch(
        _spec(profile=ResourceProfile("big", cpu=1.5, memory_mib=5000, disk_gib=60))
    )

    (call,) = rig.params("RunTask")
    assert call["overrides"]["cpu"] == "2048"  # 1.5 cores round up to the next Fargate size
    assert call["overrides"]["memory"] == "5120"
    assert call["overrides"]["ephemeralStorage"] == {"sizeInGiB": 60}


def test_launch_clamps_ephemeral_storage_to_the_fargate_ceiling(rig: Rig) -> None:
    _ready_to_run_task(rig)
    rig.stubs["ecs"].add_response("run_task", {"tasks": [{"taskArn": TASK_ARN}]})
    rig.executor.launch(
        _spec(profile=ResourceProfile("huge", cpu=1, memory_mib=2048, disk_gib=500))
    )
    (call,) = rig.params("RunTask")
    assert call["overrides"]["ephemeralStorage"] == {"sizeInGiB": 200}


def test_launch_is_idempotent_it_returns_the_existing_task(rig: Rig) -> None:
    rig.stubs["ecs"].add_response("list_tasks", {"taskArns": [TASK_ARN]})
    rig.stubs["ecs"].add_response("list_tasks", {"taskArns": []})
    rig.stubs["ecs"].add_response("describe_tasks", {"tasks": [_task()]})

    handle = rig.executor.launch(_spec())

    assert handle.ref == TASK_ARN
    assert rig.params("RunTask") == []
    assert rig.params("RegisterTaskDefinition") == []


def test_launch_stops_running_siblings_of_this_deployment_only(rig: Rig) -> None:
    sibling = _task(taskArn="arn:aws:ecs:eu-west-1:123456789012:task/c/sibling")
    sibling["tags"] = _tags(**{"peyto:launch_id": "e" * 16})
    stranger = _task(taskArn="arn:aws:ecs:eu-west-1:123456789012:task/c/stranger")
    stranger["tags"] = _tags(**{"peyto:deployment": "other", "peyto:launch_id": "d" * 16})
    _no_task_yet(rig)
    rig.stubs["ecs"].add_response(
        "list_tasks", {"taskArns": [sibling["taskArn"], stranger["taskArn"]]}
    )
    rig.stubs["ecs"].add_response("describe_tasks", {"tasks": [sibling, stranger]})
    rig.stubs["ecs"].add_response("stop_task", {})
    _image_found(rig)
    _access_point_exists(rig)
    _definition_registered(rig)
    rig.stubs["ecs"].add_response("run_task", {"tasks": [{"taskArn": TASK_ARN}]})

    rig.executor.launch(_spec())

    (stopped,) = rig.params("StopTask")
    assert stopped["task"].endswith("sibling")
    assert stopped["cluster"] == CLUSTER


def test_check_image_missing_is_ImageUnavailable(rig: Rig) -> None:
    rig.stubs["ecr"].add_client_error("describe_images", "ImageNotFoundException")

    with pytest.raises(ImageUnavailable):
        rig.executor.check_image(IMAGE)

    (call,) = rig.params("DescribeImages")
    assert call["registryId"] == "123456789012"
    assert call["repositoryName"] == "demo/models"
    assert call["imageIds"] == [{"imageDigest": f"sha256:{DIGEST}"}]


def test_check_image_other_error_is_ExecutorUnavailable(rig: Rig) -> None:
    rig.stubs["ecr"].add_client_error("describe_images", "ServerException", http_status_code=500)

    with pytest.raises(ExecutorUnavailable):
        rig.executor.check_image(IMAGE)


def test_check_image_access_denied_is_permanent(rig: Rig) -> None:
    rig.stubs["ecr"].add_client_error(
        "describe_images", "AccessDeniedException", http_status_code=400
    )

    with pytest.raises(RunFailed):
        rig.executor.check_image(IMAGE)


def test_check_image_invalid_parameter_is_permanent(rig: Rig) -> None:
    rig.stubs["ecr"].add_client_error("describe_images", "InvalidParameterException")

    with pytest.raises(RunFailed):
        rig.executor.check_image(IMAGE)


def test_check_image_throttling_is_ExecutorUnavailable(rig: Rig) -> None:
    rig.stubs["ecr"].add_client_error("describe_images", "ThrottlingException")

    with pytest.raises(ExecutorUnavailable):
        rig.executor.check_image(IMAGE)


def test_check_image_transport_error_is_ExecutorUnavailable(rig: Rig) -> None:
    from botocore.exceptions import EndpointConnectionError

    rig.executor._ecr = MagicMock()
    rig.executor._ecr.describe_images.side_effect = EndpointConnectionError(endpoint_url="x")

    with pytest.raises(ExecutorUnavailable):
        rig.executor.check_image(IMAGE)


def test_check_image_outside_ecr_is_ImageUnavailable(rig: Rig) -> None:
    with pytest.raises(ImageUnavailable):
        rig.executor.check_image(ImageRef.parse(f"localhost:5000/demo@sha256:{DIGEST}"))


def test_capacity_failure_is_ExecutorUnavailable(rig: Rig) -> None:
    _ready_to_run_task(rig)
    failure = {"reason": "Capacity is unavailable at this time", "arn": "x"}
    rig.stubs["ecs"].add_response("run_task", {"tasks": [], "failures": [failure]})

    with pytest.raises(ExecutorUnavailable, match="Capacity"):
        rig.executor.launch(_spec())


def test_throttling_is_ExecutorUnavailable(rig: Rig) -> None:
    _ready_to_run_task(rig)
    rig.stubs["ecs"].add_client_error("run_task", "ThrottlingException", http_status_code=400)

    with pytest.raises(ExecutorUnavailable):
        rig.executor.launch(_spec())


def test_permanent_client_error_is_RunFailed(rig: Rig) -> None:
    _ready_to_run_task(rig)
    rig.stubs["ecs"].add_client_error("run_task", "InvalidParameterException", http_status_code=400)

    with pytest.raises(RunFailed):
        rig.executor.launch(_spec())


def test_server_error_is_ExecutorUnavailable(rig: Rig) -> None:
    _no_task_yet(rig)
    rig.stubs["ecs"].add_client_error("list_tasks", "ServerException", http_status_code=500)

    with pytest.raises(ExecutorUnavailable):
        rig.executor.launch(_spec())


def test_profile_beyond_fargate_is_RunFailed(rig: Rig) -> None:
    _no_task_yet(rig)

    with pytest.raises(RunFailed, match="Fargate"):
        rig.executor.launch(_spec(profile=ResourceProfile("huge", cpu=8, memory_mib=4096)))


def test_failed_to_start_is_gone(rig: Rig) -> None:
    reason = "Capacity is unavailable at this time"
    stopped = _task("STOPPED", stopCode="TaskFailedToStart", stoppedReason=reason)
    rig.stubs["ecs"].add_response("describe_tasks", {"tasks": [stopped]})

    assert rig.executor.status(_handle()).state == "gone"


@pytest.mark.parametrize(
    "reason",
    [
        "CannotPullContainerError: no matching manifest for linux/arm64/v8 in the manifest list",
        "CannotPullContainerError: failed to resolve ref: manifest unknown: not found",
        "ResourceInitializationError: failed to invoke EFS utils commands to set up EFS volumes: "
        "mount.nfs4: access denied by server while mounting",
    ],
)
def test_permanent_start_failures_are_RunFailed_with_the_reason(rig: Rig, reason: str) -> None:
    stopped = _task("STOPPED", stopCode="TaskFailedToStart", stoppedReason=reason)
    rig.stubs["ecs"].add_response("describe_tasks", {"tasks": [stopped]})

    with pytest.raises(RunFailed, match=reason[:40]):
        rig.executor.status(_handle())


def test_the_container_reason_counts_for_a_permanent_start_failure(rig: Rig) -> None:
    box = {"name": "model", "reason": "CannotPullContainerError: pull access denied"}
    stopped = _task(
        "STOPPED",
        stopCode="TaskFailedToStart",
        stoppedReason="Task failed to start",
        containers=[box],
    )
    rig.stubs["ecs"].add_response("describe_tasks", {"tasks": [stopped]})

    with pytest.raises(RunFailed, match="pull access denied"):
        rig.executor.status(_handle())


@pytest.mark.parametrize(
    "reason",
    [
        "CannotPullContainerError: pull image manifest has been retried 5 time(s): i/o timeout",
        "ResourceInitializationError: unable to pull secrets: connection reset by peer",
        "CannotPullContainerError: dial tcp: lookup api.ecr: temporary failure in name resolution",
    ],
)
def test_transient_start_failures_stay_gone(rig: Rig, reason: str) -> None:
    stopped = _task("STOPPED", stopCode="TaskFailedToStart", stoppedReason=reason)
    rig.stubs["ecs"].add_response("describe_tasks", {"tasks": [stopped]})

    assert rig.executor.status(_handle()).state == "gone"


def test_oom_maps_to_oom(rig: Rig) -> None:
    box = {"name": "model", "exitCode": 137, "reason": "OutOfMemoryError: Container killed"}
    stopped = _task("STOPPED", stopCode="EssentialContainerExited", containers=[box])
    rig.stubs["ecs"].add_response("describe_tasks", {"tasks": [stopped]})

    status = rig.executor.status(_handle())

    assert (status.state, status.exit_code, status.oom) == ("exited", 137, True)


def test_exit_code_is_reported(rig: Rig) -> None:
    stopped = _task(
        "STOPPED",
        stopCode="EssentialContainerExited",
        containers=[{"name": "model", "exitCode": 0}],
    )
    rig.stubs["ecs"].add_response("describe_tasks", {"tasks": [stopped]})

    status = rig.executor.status(_handle())

    assert (status.state, status.exit_code, status.oom) == ("exited", 0, False)


def test_running_task_is_running(rig: Rig) -> None:
    rig.stubs["ecs"].add_response("describe_tasks", {"tasks": [_task("PENDING")]})

    assert rig.executor.status(_handle()).state == "running"


def test_missing_task_is_gone(rig: Rig) -> None:
    failure = {"arn": TASK_ARN, "reason": "MISSING"}
    rig.stubs["ecs"].add_response("describe_tasks", {"tasks": [], "failures": [failure]})

    assert rig.executor.status(_handle()).state == "gone"


def test_status_with_empty_ref_finds_the_task_by_tags(rig: Rig) -> None:
    rig.stubs["ecs"].add_response("list_tasks", {"taskArns": [TASK_ARN]})
    rig.stubs["ecs"].add_response("list_tasks", {"taskArns": []})
    rig.stubs["ecs"].add_response("describe_tasks", {"tasks": [_task()]})
    rig.stubs["ecs"].add_response("describe_tasks", {"tasks": [_task()]})

    assert rig.executor.status(_handle(ref="")).state == "running"


def test_status_with_empty_ref_and_no_task_is_gone(rig: Rig) -> None:
    _no_task_yet(rig)

    assert rig.executor.status(_handle(ref="")).state == "gone"


def test_kill_stops_the_task(rig: Rig) -> None:
    rig.stubs["ecs"].add_response("stop_task", {})

    rig.executor.kill(_handle(), "cancelled")

    (call,) = rig.params("StopTask")
    assert call["task"] == TASK_ARN
    assert call["reason"] == "cancelled"


def test_kill_survives_an_ECS_error(rig: Rig) -> None:
    rig.stubs["ecs"].add_client_error("stop_task", "ServerException", http_status_code=500)

    rig.executor.kill(_handle(), "cancelled")  # logged, not raised


def test_list_runs_filters_started_by(rig: Rig) -> None:
    foreign = _task(taskArn="arn:aws:ecs:eu-west-1:123456789012:task/c/foreign")
    foreign["tags"] = _tags(**{"peyto:deployment": "other"})
    rig.stubs["ecs"].add_response("list_tasks", {"taskArns": [TASK_ARN, foreign["taskArn"]]})
    rig.stubs["ecs"].add_response("list_tasks", {"taskArns": []})
    rig.stubs["ecs"].add_response("describe_tasks", {"tasks": [_task(), foreign]})

    handles = rig.executor.list_runs()

    assert [(h.run_key, h.launch_id, h.ref) for h in handles] == [(KEY, LAUNCH, TASK_ARN)]
    assert handles[0].started_at == datetime(2026, 12, 12, tzinfo=UTC)
    assert {p["startedBy"] for p in rig.params("ListTasks")} == {"peyto-demo"}
    assert {p["desiredStatus"] for p in rig.params("ListTasks")} == {"RUNNING", "STOPPED"}
    assert rig.params("DescribeTasks")[0]["include"] == ["TAGS"]


def test_list_runs_skips_tasks_with_malformed_tags(rig: Rig) -> None:
    broken = _task()
    broken["tags"] = [{"key": "peyto:deployment", "value": "demo"}]
    rig.stubs["ecs"].add_response("list_tasks", {"taskArns": [TASK_ARN]})
    rig.stubs["ecs"].add_response("list_tasks", {"taskArns": []})
    rig.stubs["ecs"].add_response("describe_tasks", {"tasks": [broken]})

    assert rig.executor.list_runs() == []


def test_cleanup_stops_the_task_and_removes_the_launch_dir(rig: Rig, tmp_path: Path) -> None:
    run_dir = rig.settings.runs_dir / D12 / KEY
    out = run_dir / "launches" / LAUNCH / "out"
    out.mkdir(parents=True)
    rig.stubs["ecs"].add_response("stop_task", {})

    rig.executor.cleanup(_handle(run_dir=str(run_dir)))

    assert not (run_dir / "launches" / LAUNCH).exists()


def test_attach_round_trips_a_handle(rig: Rig) -> None:
    handle = _handle()

    assert rig.executor.attach(handle.to_json()) == handle


def test_image_subdir_is_the_short_digest(rig: Rig) -> None:
    assert rig.executor.image_subdir(IMAGE) == D12


@pytest.mark.parametrize(
    ("cpu", "memory", "expected"),
    [
        (0.25, 400, (256, 512)),
        (0.25, 1500, (256, 2048)),
        (0.25, 2049, (512, 3072)),
        (1.0, 2048, (1024, 2048)),
        (1.0, 3000, (1024, 3072)),
        (1.5, 2048, (2048, 4096)),
        (4.0, 30720, (4096, 30720)),
    ],
)
def test_fargate_size_rounds_and_rejects(
    cpu: float, memory: int, expected: tuple[int, int]
) -> None:
    assert fargate_size(ResourceProfile("p", cpu=cpu, memory_mib=memory)) == expected


@pytest.mark.parametrize(
    "profile",
    [
        ResourceProfile("many", cpu=5, memory_mib=2048),
        ResourceProfile("big", cpu=1, memory_mib=40000),
        ResourceProfile("gpu", cpu=1, memory_mib=2048, gpu=1),
    ],
)
def test_fargate_size_rejects_what_does_not_fit(profile: ResourceProfile) -> None:
    with pytest.raises(RunFailed):
        fargate_size(profile)


def test_fargate_table_matches_the_deploy_config() -> None:
    from peyto.deploy.config import FARGATE_MEMORY as DEPLOY_TABLE

    assert FARGATE_MEMORY == DEPLOY_TABLE


def test_settings_from_env_reads_the_ecs_variables(tmp_path: Path) -> None:
    env = {
        "PEYTO_ECS_CLUSTER": "c",
        "PEYTO_ECS_SUBNETS": "subnet-a, subnet-b",
        "PEYTO_ECS_SECURITY_GROUP": "sg-1",
        "PEYTO_ECS_EXECUTION_ROLE_ARN": "arn:aws:iam::1:role/x",
        "PEYTO_ECS_EFS_ID": "fs-1",
        "PEYTO_ECS_LOG_GROUP": "/g",
        "PEYTO_ECS_REGION": "eu-west-1",
        "PEYTO_DEPLOYMENT": "demo",
        "PEYTO_RUNS_DIR": str(tmp_path),
    }

    settings = EcsSettings.from_env(env)

    assert settings.subnets == ("subnet-a", "subnet-b")
    assert settings.deployment == "demo"
    assert settings.runs_dir == tmp_path


def test_settings_from_env_names_what_is_missing() -> None:
    with pytest.raises(ValueError, match="PEYTO_ECS_CLUSTER"):
        EcsSettings.from_env({})


def _point(state: str, point_id: str = AP_ID) -> dict[str, Any]:
    return {
        "AccessPointId": point_id,
        "LifeCycleState": state,
        "Tags": [
            {"Key": "peyto:image", "Value": D12},
            {"Key": "peyto:deployment", "Value": "demo"},
        ],
    }


def test_a_lost_create_race_uses_the_access_point_the_other_worker_made(rig: Rig) -> None:
    rig.stubs["efs"].add_response("describe_access_points", {"AccessPoints": []})
    rig.stubs["efs"].add_client_error(
        "create_access_point", "AccessPointAlreadyExists", http_status_code=409
    )
    rig.stubs["efs"].add_response("describe_access_points", {"AccessPoints": [_point("available")]})

    assert rig.executor._access_point(D12) == AP_ID


def test_a_create_race_whose_winner_is_not_visible_yet_is_ExecutorUnavailable(rig: Rig) -> None:
    rig.stubs["efs"].add_response("describe_access_points", {"AccessPoints": []})
    rig.stubs["efs"].add_client_error(
        "create_access_point", "AccessPointAlreadyExists", http_status_code=409
    )
    rig.stubs["efs"].add_response("describe_access_points", {"AccessPoints": []})

    with pytest.raises(ExecutorUnavailable):
        rig.executor._access_point(D12)


def test_an_access_point_in_error_is_replaced_under_another_token(rig: Rig) -> None:
    rig.stubs["efs"].add_response(
        "describe_access_points", {"AccessPoints": [_point("error", "fsap-broken")]}
    )
    rig.stubs["efs"].add_response(
        "create_access_point", {"AccessPointId": AP_ID, "LifeCycleState": "available"}
    )

    assert rig.executor._access_point(D12) == AP_ID

    (made,) = rig.params("CreateAccessPoint")
    assert made["ClientToken"] != f"demo-{D12}"


def test_a_deleting_access_point_is_not_used(rig: Rig) -> None:
    rig.stubs["efs"].add_response(
        "describe_access_points", {"AccessPoints": [_point("deleting", "fsap-old")]}
    )
    rig.stubs["efs"].add_response(
        "create_access_point", {"AccessPointId": AP_ID, "LifeCycleState": "available"}
    )

    assert rig.executor._access_point(D12) == AP_ID


def test_a_creating_access_point_is_polled_until_available(rig: Rig) -> None:
    rig.stubs["efs"].add_response("describe_access_points", {"AccessPoints": []})
    rig.stubs["efs"].add_response(
        "create_access_point", {"AccessPointId": AP_ID, "LifeCycleState": "creating"}
    )
    rig.stubs["efs"].add_response("describe_access_points", {"AccessPoints": [_point("creating")]})
    rig.stubs["efs"].add_response("describe_access_points", {"AccessPoints": [_point("available")]})

    assert rig.executor._access_point(D12) == AP_ID
    assert rig.executor._access_point(D12) == AP_ID  # now cached


def test_an_access_point_that_never_becomes_available_is_ExecutorUnavailable(rig: Rig) -> None:
    rig.stubs["efs"].add_response("describe_access_points", {"AccessPoints": [_point("creating")]})
    for _ in range(AP_POLLS):
        rig.stubs["efs"].add_response(
            "describe_access_points", {"AccessPoints": [_point("creating")]}
        )

    with pytest.raises(ExecutorUnavailable, match="available"):
        rig.executor._access_point(D12)
    assert D12 not in rig.executor._access_points  # not cached: the next call looks again


def test_a_transport_error_looking_up_the_task_definition_is_ExecutorUnavailable(rig: Rig) -> None:
    from botocore.exceptions import EndpointConnectionError

    rig.executor._ecs = MagicMock()
    rig.executor._ecs.describe_task_definition.side_effect = EndpointConnectionError(
        endpoint_url="x"
    )

    with pytest.raises(ExecutorUnavailable):
        rig.executor._existing_definition(FAMILY, AP_ID, str(IMAGE))


def test_an_unexpected_client_error_looking_up_the_task_definition_is_not_a_missing_family(
    rig: Rig,
) -> None:
    rig.stubs["ecs"].add_client_error("describe_task_definition", "AccessDeniedException")

    with pytest.raises(RunFailed):
        rig.executor._existing_definition(FAMILY, AP_ID, str(IMAGE))


def test_registered_definitions_and_run_tasks_carry_the_deployment_tags_iam_requires(
    rig: Rig,
) -> None:
    _ready_to_run_task(rig)
    rig.stubs["ecs"].add_response("run_task", {"tasks": [{"taskArn": TASK_ARN}]})

    rig.executor.launch(_spec())

    (registered,) = rig.params("RegisterTaskDefinition")
    assert {"key": "peyto:deployment", "value": "demo"} in registered["tags"]
    (ran,) = rig.params("RunTask")
    tags = {t["key"] for t in ran["tags"]}
    assert {"peyto:deployment", "peyto:run_key"} <= tags  # what StopTask is conditioned on
