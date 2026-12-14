"""The ECS adapter: a model run as a Fargate task with a fixed, locked-down task definition.

The worker registers (and caches) one task definition per image digest, family
``<deployment>-model-<digest[:12]>``, because RunTask cannot change the image. The definition is
the template: ARM64, no task role (the model has no AWS identity), the execution role only pulls
the image and writes logs, a read-only root, a non-root user, no capabilities, ``HOME=/tmp`` as
the only environment and no secrets. Run directories live on EFS, reached through an access point
per image digest (root ``/runs/<digest[:12]>``), so a task sees only runs of its own image. The
worker's own mount sees the same files at ``<PEYTO_RUNS_DIR>/<digest[:12]>/<run_key>``.

Launches are idempotent by ``(run_key, launch_id)``: every task is tagged with them and looked up
before ``run_task``. Only tasks of this deployment (``startedBy`` and the ``peyto:deployment``
tag) are ever listed, stopped or swept. ``boto3`` (the ``executor-ecs`` extra) is imported when
the adapter builds its clients, so the base install does not need it.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

from peyto.executor.port import (
    ExecutorUnavailable,
    ImageRef,
    ImageUnavailable,
    LaunchSpec,
    PreparedRun,
    ResourceProfile,
    RunFailed,
    RunHandle,
    RunOutcome,
    RunStatus,
)
from peyto.executor.rundir import (
    OOM_EXIT_CODE,
    SIGTERM_EXIT_CODE,
    read_outcome,
    remove_launch_dir,
)

__all__ = [
    "CONTAINER_NAME",
    "CONTAINER_RUNS",
    "EcsExecutor",
    "EcsSettings",
    "fargate_size",
    "task_definition_body",
]

log = logging.getLogger(__name__)

CONTAINER_NAME = "model"
CONTAINER_RUNS = "/runs"  # where the run directories of an image appear inside its task
RUNNER_UID = 10001
DIGEST_CHARS = 12
DEFAULT_RUNS_DIR = "/var/lib/peyto/runs"
MAX_STARTED_BY = 36  # the ECS limit on startedBy (letters, digits, - / and _ only)
AP_POLLS = 5  # looks at a new access point before giving up (ExecutorUnavailable)
AP_POLL_SECONDS = 2.0
DESCRIBE_BATCH = 100  # DescribeTasks takes up to 100 tasks
DEFAULT_DISK_GIB = 21
MAX_EPHEMERAL_GIB = 200  # the Fargate ceiling
# Fargate: task cpu units -> (smallest, largest) memory in MiB; memory moves in 1 GiB steps
# (a 256-unit task also takes 512 MiB). deploy/config.py keeps the same table (a test checks).
FARGATE_MEMORY: dict[int, tuple[int, int]] = {
    256: (512, 2048),
    512: (1024, 4096),
    1024: (2048, 8192),
    2048: (4096, 16384),
    4096: (8192, 30720),
}
MIB_STEP = 1024
MAX_TASK_UNITS = 4096
UNITS_PER_CORE = 1024
_RUNNING = frozenset(
    (
        "PROVISIONING",
        "PENDING",
        "ACTIVATING",
        "RUNNING",
        "DEACTIVATING",
        "STOPPING",
        "DEPROVISIONING",
    )
)
# Errors a retry can cure: throttling, a busy or failing service.
_TRANSIENT_CODES = frozenset(
    {
        "ThrottlingException",
        "Throttling",
        "ThrottledException",
        "RequestLimitExceeded",
        "TooManyRequestsException",
        "LimitExceededException",
        "ServerException",
        "ServiceUnavailable",
        "ServiceUnavailableException",
        "InternalFailure",
        "InternalServiceError",
        "RequestTimeout",
        "RequestTimeoutException",
    }
)
# Why a task that never started will never start: the image or the mount is wrong.
_PERMANENT_START = ("CannotPullContainer", "ResourceInitializationError", "access denied by server")
# ... unless the text also names a cause that comes and goes.
_TRANSIENT_START = (
    "timeout",
    "timed out",
    "deadline exceeded",
    "connection reset",
    "connection refused",
    "temporary failure",
    "temporarily",
    "capacity",
    "throttl",
    "try again",
    "service unavailable",
    "internal error",
)
_ECR_HOST = re.compile(
    r"^(?P<account>\d{12})\.dkr\.ecr(?:-fips)?\.[a-z0-9-]+\.amazonaws\.com(?:\.cn)?$"
)
_ENV_NAMES = {
    "cluster": "PEYTO_ECS_CLUSTER",
    "subnets": "PEYTO_ECS_SUBNETS",
    "security_group": "PEYTO_ECS_SECURITY_GROUP",
    "execution_role_arn": "PEYTO_ECS_EXECUTION_ROLE_ARN",
    "efs_id": "PEYTO_ECS_EFS_ID",
    "log_group": "PEYTO_ECS_LOG_GROUP",
    "region": "PEYTO_ECS_REGION",
}


_BAD_POINT_STATES = frozenset({"error", "deleting", "deleted"})


@dataclass(frozen=True)
class _Point:
    """An EFS access point and its lifecycle state."""

    id: str
    state: str


@dataclass(frozen=True)
class EcsSettings:
    """Where and how model tasks run (rendered into the workers' environment)."""

    cluster: str
    subnets: tuple[str, ...]
    security_group: str
    execution_role_arn: str
    efs_id: str
    log_group: str
    region: str
    deployment: str = "peyto"
    runs_dir: Path = Path(DEFAULT_RUNS_DIR)

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> EcsSettings:
        """Read the ``PEYTO_ECS_*`` settings, ``PEYTO_DEPLOYMENT`` and ``PEYTO_RUNS_DIR``.

        Raises:
            ValueError: If a required setting is missing or empty.
        """
        missing = [name for name in _ENV_NAMES.values() if not env.get(name)]
        subnets = tuple(s.strip() for s in (env.get("PEYTO_ECS_SUBNETS") or "").split(",") if s)
        if missing or not subnets:
            raise ValueError(
                f"PEYTO_EXECUTOR=ecs needs {', '.join(sorted(missing or {'subnets'}))}"
            )
        return cls(
            cluster=env["PEYTO_ECS_CLUSTER"],
            subnets=subnets,
            security_group=env["PEYTO_ECS_SECURITY_GROUP"],
            execution_role_arn=env["PEYTO_ECS_EXECUTION_ROLE_ARN"],
            efs_id=env["PEYTO_ECS_EFS_ID"],
            log_group=env["PEYTO_ECS_LOG_GROUP"],
            region=env["PEYTO_ECS_REGION"],
            deployment=env.get("PEYTO_DEPLOYMENT") or "peyto",
            runs_dir=Path(env.get("PEYTO_RUNS_DIR") or DEFAULT_RUNS_DIR),
        )


def fargate_size(profile: ResourceProfile) -> tuple[int, int]:
    """The smallest Fargate ``(cpu units, memory MiB)`` that holds ``profile``.

    Raises:
        RunFailed: If the profile needs a GPU or is larger than Fargate offers.
    """
    if profile.gpu > 0:
        raise RunFailed(f"profile {profile.name!r} needs a GPU, which Fargate does not have")
    wanted = profile.cpu * UNITS_PER_CORE
    for units, (low, high) in FARGATE_MEMORY.items():
        if units < wanted or profile.memory_mib > high:
            continue
        step = 512 if units == 256 and profile.memory_mib <= low else MIB_STEP
        memory = max(low, -(-profile.memory_mib // step) * step)
        if memory <= high:
            return units, memory
    raise RunFailed(
        f"profile {profile.name!r} (cpu {profile.cpu}, {profile.memory_mib} MiB) does not fit a "
        "Fargate task (largest: 4 vCPU, 30 GiB)"
    )


def digest12(image: ImageRef) -> str:
    """The short digest that names an image's task definition family and access point."""
    return image.digest[:DIGEST_CHARS]


def task_definition_body(
    settings: EcsSettings, image: ImageRef, access_point_id: str
) -> dict[str, Any]:
    """The ``register_task_definition`` arguments: the fixed template for one image.

    Pure: nothing here depends on a request. There is no ``taskRoleArn``, no ``secrets`` and no
    environment but ``HOME``. The task is sized at Fargate's maximum, and each run lowers
    ``cpu`` and ``memory`` through RunTask overrides.
    """
    tags = _deployment_tags(settings, digest12(image))
    units, memory = MAX_TASK_UNITS, FARGATE_MEMORY[MAX_TASK_UNITS][1]
    return {
        "family": f"{settings.deployment}-model-{digest12(image)}",
        "requiresCompatibilities": ["FARGATE"],
        "networkMode": "awsvpc",
        "runtimePlatform": {"cpuArchitecture": "ARM64", "operatingSystemFamily": "LINUX"},
        "cpu": str(units),
        "memory": str(memory),
        "executionRoleArn": settings.execution_role_arn,
        "volumes": [
            {"name": "tmp"},
            {
                "name": "runs",
                "efsVolumeConfiguration": {
                    "fileSystemId": settings.efs_id,
                    "transitEncryption": "ENABLED",
                    "authorizationConfig": {"accessPointId": access_point_id, "iam": "DISABLED"},
                },
            },
        ],
        "containerDefinitions": [
            {
                "name": CONTAINER_NAME,
                "image": str(image),
                "essential": True,
                "readonlyRootFilesystem": True,
                "user": str(RUNNER_UID),
                "linuxParameters": {"capabilities": {"drop": ["ALL"]}, "initProcessEnabled": True},
                "environment": [{"name": "HOME", "value": "/tmp"}],
                "mountPoints": [
                    {"sourceVolume": "tmp", "containerPath": "/tmp", "readOnly": False},
                    {"sourceVolume": "runs", "containerPath": CONTAINER_RUNS, "readOnly": False},
                ],
                "logConfiguration": {
                    "logDriver": "awslogs",
                    "options": {
                        "awslogs-group": settings.log_group,
                        "awslogs-region": settings.region,
                        "awslogs-stream-prefix": "model",
                    },
                },
            }
        ],
        "tags": tags,
    }


def _deployment_tags(settings: EcsSettings, digest: str) -> list[dict[str, str]]:
    return [
        {"key": "peyto:deployment", "value": settings.deployment},
        {"key": "peyto:image", "value": digest},
    ]


def _error_code(exc: Exception) -> str:
    response: Mapping[str, Any] = getattr(exc, "response", None) or {}
    return str(response.get("Error", {}).get("Code", ""))


def _http_status(exc: Exception) -> int:
    response: Mapping[str, Any] = getattr(exc, "response", None) or {}
    return int(response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0))


def _is_transient(exc: Exception) -> bool:
    """Whether retrying could help: throttling, a 5xx, or a transport failure."""
    from botocore.exceptions import BotoCoreError, ClientError

    if isinstance(exc, ClientError):
        return _error_code(exc) in _TRANSIENT_CODES or _http_status(exc) >= 500
    return isinstance(exc, BotoCoreError | OSError)


def _fail(exc: Exception, what: str) -> Exception:
    """Map an AWS error to the port's errors: a 4xx is permanent, the rest transient."""
    from botocore.exceptions import ClientError

    if isinstance(exc, ClientError) and not _is_transient(exc):
        return RunFailed(f"ECS refused to {what}: {_error_code(exc)}: {exc}", category="executor")
    return ExecutorUnavailable(f"cannot {what}: {exc}")


def _tag_map(task: Mapping[str, Any]) -> dict[str, str]:
    return {t["key"]: t["value"] for t in task.get("tags", [])}


def _chunks(items: Sequence[str], size: int) -> Iterator[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _ephemeral_gib(disk_gib: int) -> int:
    """Fargate ephemeral storage for a profile: at least the 21 GiB default.

    Raises:
        RunFailed: If the profile asks for more than Fargate's 200 GiB (a permanent error).
    """
    if disk_gib > MAX_EPHEMERAL_GIB:
        raise RunFailed(
            f"profile disk_gib {disk_gib} exceeds the Fargate ephemeral storage limit of "
            f"{MAX_EPHEMERAL_GIB} GiB",
            category="config",
        )
    return max(disk_gib, DEFAULT_DISK_GIB)


class EcsExecutor:
    """Runs model runs as ECS Fargate tasks, one task definition per image digest."""

    kind: ClassVar[str] = "ecs"
    detachable: ClassVar[bool] = True
    file_based: ClassVar[bool] = True

    def __init__(
        self,
        settings: EcsSettings,
        *,
        ecs: Any = None,
        efs: Any = None,
        ecr: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._sleep = sleep
        self._s = settings
        if ecs is None or efs is None or ecr is None:
            import boto3  # the executor-ecs extra

            ecs = ecs or boto3.client("ecs", region_name=settings.region)
            efs = efs or boto3.client("efs", region_name=settings.region)
            ecr = ecr or boto3.client("ecr", region_name=settings.region)
        self._ecs, self._efs, self._ecr = ecs, efs, ecr
        self._lock = threading.Lock()
        self._access_points: dict[str, str] = {}
        self._task_definitions: dict[str, str] = {}

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> EcsExecutor:
        """Build from ``PEYTO_ECS_*``, ``PEYTO_DEPLOYMENT`` and ``PEYTO_RUNS_DIR``.

        Raises:
            ValueError: If a required setting is missing.
        """
        return cls(EcsSettings.from_env(env))

    @property
    def _started_by(self) -> str:
        return f"peyto-{self._s.deployment}"[:MAX_STARTED_BY]

    def image_subdir(self, image: ImageRef) -> str:
        """The directory under ``PEYTO_RUNS_DIR`` that holds the runs of ``image``."""
        return digest12(image)

    # -- calling AWS ---------------------------------------------------------------------

    def _call(self, what: str, call: Callable[..., Any], /, **kwargs: Any) -> Any:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            return call(**kwargs)
        except (ClientError, BotoCoreError, OSError) as exc:
            raise _fail(exc, what) from exc

    # -- access points and task definitions ------------------------------------------------

    def _access_point(self, digest: str) -> str:
        with self._lock:
            if digest in self._access_points:
                return self._access_points[digest]
            usable, unusable = self._find_access_point(digest)
            if usable is None:
                usable = self._create_access_point(digest, unusable)
            self._await_available(usable)
            self._access_points[digest] = usable.id
            return usable.id

    def _find_access_point(self, digest: str) -> tuple[_Point | None, int]:
        """This deployment's access point of ``digest``, and how many unusable ones exist.

        Points in ``error``, ``deleting`` or ``deleted`` are skipped (and counted, so a
        replacement is made under another client token).
        """
        token: str | None = None
        unusable = 0
        usable: _Point | None = None
        while True:
            args: dict[str, Any] = {"FileSystemId": self._s.efs_id}
            if token:
                args["NextToken"] = token
            page = self._call("look up EFS access points", self._efs.describe_access_points, **args)
            for point in page.get("AccessPoints", []):
                tags = {t["Key"]: t["Value"] for t in point.get("Tags", [])}
                if (
                    tags.get("peyto:image") != digest
                    or tags.get("peyto:deployment") != self._s.deployment
                ):
                    continue
                state = str(point.get("LifeCycleState") or "available")
                if state in _BAD_POINT_STATES:
                    unusable += 1
                elif usable is None:
                    usable = _Point(str(point["AccessPointId"]), state)
            token = page.get("NextToken")
            if not token:
                return usable, unusable

    def _create_access_point(self, digest: str, replaced: int) -> _Point:
        from botocore.exceptions import BotoCoreError, ClientError

        suffix = f"-{replaced}" if replaced else ""
        try:
            made = self._efs.create_access_point(
                ClientToken=f"{self._s.deployment}-{digest}{suffix}"[:64],
                FileSystemId=self._s.efs_id,
                PosixUser={"Uid": RUNNER_UID, "Gid": RUNNER_UID},
                RootDirectory={
                    "Path": f"/runs/{digest}",
                    "CreationInfo": {
                        "OwnerUid": RUNNER_UID,
                        "OwnerGid": RUNNER_UID,
                        "Permissions": "0750",
                    },
                },
                Tags=[
                    {"Key": "Name", "Value": f"{self._s.deployment}-model-{digest}"},
                    *(
                        {"Key": t["key"], "Value": t["value"]}
                        for t in _deployment_tags(self._s, digest)
                    ),
                ],
            )
        except ClientError as exc:
            if _error_code(exc) != "AccessPointAlreadyExists":
                raise _fail(exc, "create an EFS access point") from exc
            # Another worker (same client token) won the race: use what it made.
            usable, _ = self._find_access_point(digest)
            if usable is None:
                raise ExecutorUnavailable(
                    f"the EFS access point of {digest} exists but is not visible yet"
                ) from exc
            return usable
        except (BotoCoreError, OSError) as exc:
            raise ExecutorUnavailable(f"cannot create an EFS access point: {exc}") from exc
        return _Point(str(made["AccessPointId"]), str(made.get("LifeCycleState") or "creating"))

    def _await_available(self, point: _Point) -> None:
        """Wait (bounded) until the access point can be mounted.

        Raises:
            ExecutorUnavailable: If it is not available after ``AP_POLLS`` looks.
        """
        state = point.state
        for attempt in range(AP_POLLS + 1):
            if state == "available":
                return
            if attempt == AP_POLLS:
                break
            self._sleep(AP_POLL_SECONDS)
            page = self._call(
                "look up the EFS access point",
                self._efs.describe_access_points,
                AccessPointId=point.id,
            )
            found = page.get("AccessPoints") or []
            state = str(found[0].get("LifeCycleState")) if found else "missing"
            if state in _BAD_POINT_STATES or state == "missing":
                break
        raise ExecutorUnavailable(f"EFS access point {point.id} is {state}, not available yet")

    def _task_definition(self, image: ImageRef) -> str:
        digest = digest12(image)
        with self._lock:
            cached = self._task_definitions.get(digest)
        if cached is not None:
            return cached
        access_point = self._access_point(digest)
        body = task_definition_body(self._s, image, access_point)
        arn = self._existing_definition(body["family"], access_point, str(image))
        if arn is None:
            made = self._call(
                "register the model task definition",
                self._ecs.register_task_definition,
                **body,
            )
            arn = str(made["taskDefinition"]["taskDefinitionArn"])
        with self._lock:
            self._task_definitions[digest] = arn
        return arn

    def _existing_definition(self, family: str, access_point: str, image: str) -> str | None:
        """The family's active revision, when it still matches this template."""
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            found = self._ecs.describe_task_definition(taskDefinition=family)["taskDefinition"]
        except ClientError as exc:
            # ECS has no specific code for an unknown family: a ClientException that says so.
            if _error_code(exc) == "ClientException" and "Unable to describe" in str(exc):
                return None
            raise _fail(exc, "look up the model task definition") from exc
        except (BotoCoreError, OSError) as exc:
            raise ExecutorUnavailable(f"cannot look up the model task definition: {exc}") from exc
        points = [
            v.get("efsVolumeConfiguration", {}).get("authorizationConfig", {}).get("accessPointId")
            for v in found.get("volumes", [])
        ]
        images = [c.get("image") for c in found.get("containerDefinitions", [])]
        if found.get("status") != "ACTIVE" or access_point not in points or image not in images:
            return None
        return str(found["taskDefinitionArn"])

    # -- the port --------------------------------------------------------------------------

    def launch(self, spec: LaunchSpec) -> RunHandle:
        """Start the task of ``spec``; idempotent by ``(run_key, launch_id)``.

        A launch that already exists is returned as it is. Other running tasks of the run are
        stopped first.

        Raises:
            ImageUnavailable: If the image is not in ECR.
            RunFailed: If ECS refuses the task (a permanent error) or the profile does not fit.
            ExecutorUnavailable: If ECS cannot be reached, throttles or has no capacity.
        """
        existing = self.find(spec.run_key, spec.launch_id)
        if existing is not None:
            return existing
        units, memory = fargate_size(spec.profile)
        disk = _ephemeral_gib(spec.profile.disk_gib)
        self._stop_siblings(spec.run_key)
        self.check_image(spec.image)
        started_at = datetime.now(UTC)
        answer = self._call(
            "start the model task",
            self._ecs.run_task,
            cluster=self._s.cluster,
            taskDefinition=self._task_definition(spec.image),
            launchType="FARGATE",
            count=1,
            clientToken=f"{spec.run_key}-{spec.launch_id}"[:64],
            startedBy=self._started_by,
            enableExecuteCommand=False,
            networkConfiguration={
                "awsvpcConfiguration": {
                    "subnets": list(self._s.subnets),
                    "securityGroups": [self._s.security_group],
                    "assignPublicIp": "DISABLED",
                }
            },
            overrides={
                "cpu": str(units),
                "memory": str(memory),
                "ephemeralStorage": {"sizeInGiB": disk},
                "containerOverrides": [
                    {
                        "name": CONTAINER_NAME,
                        "command": [
                            "run",
                            "--dir",
                            f"{CONTAINER_RUNS}/{spec.run_key}",
                            "--launch",
                            spec.launch_id,
                        ],
                    }
                ],
            },
            tags=self._run_tags(spec, started_at),
        )
        tasks = answer.get("tasks") or []
        if answer.get("failures") or not tasks:
            reasons = "; ".join(
                f"{f.get('reason', '?')} {f.get('detail', '')}".strip()
                for f in answer.get("failures", [])
            )
            raise ExecutorUnavailable(f"ECS did not start the model task: {reasons or 'no task'}")
        return RunHandle(
            kind=self.kind,
            role=spec.role,
            run_key=spec.run_key,
            launch_id=spec.launch_id,
            ref=str(tasks[0]["taskArn"]),
            run_dir=str(self._run_dir(spec.image, spec.run_key)),
            image=str(spec.image),
            started_at=started_at,
            queue=spec.queue,
        )

    def _run_dir(self, image: ImageRef | str, run_key: str) -> Path:
        digest = digest12(image) if isinstance(image, ImageRef) else image
        return self._s.runs_dir / digest / run_key

    def _run_tags(self, spec: LaunchSpec, started_at: datetime) -> list[dict[str, str]]:
        values = {
            "peyto:deployment": self._s.deployment,
            "peyto:run_key": spec.run_key,
            "peyto:launch_id": spec.launch_id,
            "peyto:role": spec.role,
            "peyto:job": spec.job_id,
            "peyto:queue": spec.queue or "",
            "peyto:image": digest12(spec.image),
            "peyto:started_at": started_at.astimezone(UTC).isoformat(),
        }
        return [{"key": k, "value": v} for k, v in values.items() if v]

    def start(self, run: PreparedRun) -> RunHandle:
        """Launch the task of a prepared run; returns at once."""
        if run.image is None:
            raise ImageUnavailable("a container run needs a model image")
        request = run.request
        return self.launch(
            LaunchSpec(
                image=run.image,
                run_key=request.run_key,
                launch_id=run.launch_id,
                profile=run.profile,
                role=request.role,
                job_id=run.job_id,
                queue=run.queue,
            )
        )

    def _stop_siblings(self, run_key: str) -> None:
        for task in self._tasks(desired="RUNNING"):
            if _tag_map(task).get("peyto:run_key") == run_key:
                self._stop(str(task["taskArn"]), "a newer launch of the run started")

    def _stop(self, task_arn: str, reason: str) -> None:
        self._call(
            "stop the model task",
            self._ecs.stop_task,
            cluster=self._s.cluster,
            task=task_arn,
            reason=reason[:250],
        )

    def _task_arns(self, desired: str) -> list[str]:
        arns: list[str] = []
        token: str | None = None
        while True:
            args: dict[str, Any] = {
                "cluster": self._s.cluster,
                "startedBy": self._started_by,
                "desiredStatus": desired,
            }
            if token:
                args["nextToken"] = token
            page = self._call("list model tasks", self._ecs.list_tasks, **args)
            arns += page.get("taskArns", [])
            token = page.get("nextToken")
            if not token:
                return arns

    def _tasks(self, *, desired: str | None = None) -> list[dict[str, Any]]:
        """This deployment's tasks (running, or running and recently stopped), with their tags."""
        wanted = [desired] if desired else ["RUNNING", "STOPPED"]
        arns = [arn for state in wanted for arn in self._task_arns(state)]
        found: list[dict[str, Any]] = []
        for chunk in _chunks(arns, DESCRIBE_BATCH):
            described = self._call(
                "describe model tasks",
                self._ecs.describe_tasks,
                cluster=self._s.cluster,
                tasks=list(chunk),
                include=["TAGS"],
            )
            found += [
                t
                for t in described.get("tasks", [])
                if _tag_map(t).get("peyto:deployment") == self._s.deployment
            ]
        return found

    def find(self, run_key: str, launch_id: str) -> RunHandle | None:
        """The task of one launch of this deployment (running or recently stopped), or ``None``."""
        for task in self._tasks():
            tags = _tag_map(task)
            if tags.get("peyto:run_key") == run_key and tags.get("peyto:launch_id") == launch_id:
                return self._safe_handle(task)
        return None

    def _safe_handle(self, task: Mapping[str, Any]) -> RunHandle | None:
        try:
            return self._handle_of(task)
        except (KeyError, ValueError, TypeError):
            log.warning("skipping task %s: malformed peyto tags", task.get("taskArn"))
            return None

    def _handle_of(self, task: Mapping[str, Any]) -> RunHandle:
        tags = _tag_map(task)
        key = tags["peyto:run_key"]
        return RunHandle(
            kind=self.kind,
            role=tags.get("peyto:role", "train"),  # type: ignore[arg-type]
            run_key=key,
            launch_id=tags["peyto:launch_id"],
            ref=str(task["taskArn"]),
            run_dir=str(self._run_dir(tags["peyto:image"], key)),
            image=None,
            started_at=datetime.fromisoformat(tags["peyto:started_at"]),
            queue=tags.get("peyto:queue") or None,
        )

    def status(self, handle: RunHandle) -> RunStatus:
        """Running, exited (with the exit code, and whether it ran out of memory) or gone.

        Raises:
            RunFailed: If the task could never start and a retry would fail the same way (a
                missing or wrong-platform image, an EFS mount denial).
            ExecutorUnavailable: If ECS cannot be reached.
        """
        if not handle.ref:  # recorded before the start answered: look it up by its tags
            found = self.find(handle.run_key, handle.launch_id)
            if found is None:
                return RunStatus("gone")
            handle = found
        answer = self._call(
            "inspect the model task",
            self._ecs.describe_tasks,
            cluster=self._s.cluster,
            tasks=[handle.ref],
        )
        tasks = answer.get("tasks") or []
        if not tasks:  # failures[].reason == "MISSING": ECS forgets stopped tasks after an hour
            return RunStatus("gone")
        return _status_of(tasks[0])

    def result(self, handle: RunHandle) -> RunOutcome:
        """Read and validate the launch's output files from EFS."""
        return read_outcome(Path(handle.run_dir), handle.launch_id, self.status(handle))

    def kill(self, handle: RunHandle, reason: str) -> None:
        """Ask ECS to stop the task (SIGTERM, then SIGKILL after its stop timeout)."""
        log.info("stopping run %s: %s", handle.run_key, reason)
        ref = handle.ref
        try:
            if not ref:
                found = self.find(handle.run_key, handle.launch_id)
                if found is None:
                    return
                ref = found.ref
            self._stop(ref, reason)
        except (ExecutorUnavailable, RunFailed):
            log.exception("could not stop the task of run %s", handle.run_key)

    def cleanup(self, handle: RunHandle) -> None:
        """Stop the task if it still runs, then remove the launch directory."""
        if handle.ref:
            try:
                self._stop(handle.ref, "cleanup")
            except RunFailed as exc:  # a task ECS no longer knows is already gone
                log.info("task of run %s needs no stop: %s", handle.run_key, exc)
        remove_launch_dir(
            handle.run_dir, handle.run_key, handle.launch_id, runs_root=self._s.runs_dir
        )

    def attach(self, data: Mapping[str, Any]) -> RunHandle:
        """Rebuild a persisted handle; ``status`` reports ``gone`` if the task is not there."""
        return RunHandle.from_json(data)

    def check_image(self, image: ImageRef) -> None:
        """Make sure the image is in ECR.

        Raises:
            ImageUnavailable: If the repository or the digest does not exist (or the registry
                is not ECR, which Fargate tasks without a task role cannot pull from).
            RunFailed: If ECR refuses the lookup for good (access denied, a bad request).
            ExecutorUnavailable: If ECR cannot be reached, throttles or fails.
        """
        from botocore.exceptions import BotoCoreError, ClientError

        host = _ECR_HOST.match(image.registry)
        if host is None:
            raise ImageUnavailable(f"image {image} is not in an ECR registry")
        try:
            self._ecr.describe_images(
                registryId=host["account"],
                repositoryName=image.path,
                imageIds=[{"imageDigest": f"sha256:{image.digest}"}],
            )
        except ClientError as exc:
            if _error_code(exc) in ("ImageNotFoundException", "RepositoryNotFoundException"):
                raise ImageUnavailable(f"image {image} was not found in ECR") from exc
            raise _fail(exc, f"look up image {image}") from exc
        except (BotoCoreError, OSError) as exc:
            raise ExecutorUnavailable(f"cannot look up image {image}: {exc}") from exc

    def list_runs(self) -> list[RunHandle]:
        """This deployment's tasks, running or recently stopped, as handles (for the sweeper)."""
        return [h for t in self._tasks() if (h := self._safe_handle(t)) is not None]


def _start_failure(task: Mapping[str, Any], containers: Sequence[Mapping[str, Any]]) -> None:
    """Raise ``RunFailed`` when a task that never started cannot start on a retry either.

    A manifest or platform mismatch, a missing image, or an EFS mount denial fails the same way
    every time, so looping on ``gone`` would never end. Capacity and network causes pass.
    """
    reasons = " ".join(
        [str(task.get("stoppedReason") or ""), *(str(c.get("reason") or "") for c in containers)]
    )
    lowered = reasons.lower()
    permanent = any(marker in reasons for marker in _PERMANENT_START)
    if permanent and not any(marker in lowered for marker in _TRANSIENT_START):
        raise RunFailed(
            f"the model task could not start: {reasons.strip()[:400]}", category="start"
        )


def _status_of(task: Mapping[str, Any]) -> RunStatus:
    if task.get("lastStatus") in _RUNNING:
        return RunStatus("running")
    containers = task.get("containers") or []
    if task.get("stopCode") == "TaskFailedToStart":
        _start_failure(task, containers)
        return RunStatus("gone")  # never ran for a transient reason (capacity, a network blip)

    box = next((c for c in containers if c.get("name") == CONTAINER_NAME), None)
    code = (box or {}).get("exitCode")
    reasons = f"{task.get('stoppedReason', '')} {(box or {}).get('reason', '')}"
    oom = "OutOfMemory" in reasons
    if code is None:
        if oom:
            return RunStatus("exited", exit_code=OOM_EXIT_CODE, oom=True)
        if task.get("stopCode") == "UserInitiated":
            return RunStatus("exited", exit_code=SIGTERM_EXIT_CODE)
        return RunStatus("gone")  # stopped without the container ever exiting
    return RunStatus("exited", exit_code=int(code), oom=oom)
