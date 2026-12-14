"""The deployment file, ``peyto.deploy.yaml``.

One file describes one deployment: where it runs (``target``), where its secrets live, how many
of each service run, and the front door. It holds no secret values, and there is no field that
could: unknown keys are rejected. Services never read this file; ``peyto-deploy render`` turns it
into what the target needs.
"""

from __future__ import annotations

import ipaddress
import re
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

__all__ = [
    "COMPOSE_TARGETS",
    "DEFAULT_DRAIN_SECONDS",
    "FARGATE_MAX_STOP_TIMEOUT",
    "LOCAL_HOST",
    "PLANNED_TARGETS",
    "STOP_MARGIN_SECONDS",
    "Aws",
    "Azure",
    "ConfigError",
    "Database",
    "DeployConfig",
    "FrontDoor",
    "Gcp",
    "Image",
    "Models",
    "Profile",
    "Secrets",
    "Serve",
    "Services",
    "Sso",
    "Storage",
    "Target",
    "Unit",
    "WorkerUnit",
    "load_config",
    "resolve_dir",
]

Target = Literal["compose", "compose-cloud", "aws", "azure", "gcp"]
COMPOSE_TARGETS = ("compose", "compose-cloud")
# Accepted and validated in the deploy file, but with no renderer yet (I-41, after v0).
PLANNED_TARGETS = ("azure", "gcp")
LOCAL_HOST = "peyto.localhost"
STORES = {
    "compose": ("none",),
    "compose-cloud": ("file", "keychain"),
    "aws": ("aws",),
    "azure": ("azure",),
    "gcp": ("gcp",),
}
SSO = {
    "compose": ("none",),
    "compose-cloud": ("dex",),
    "aws": ("cognito",),
    "azure": ("entra",),
    "gcp": ("google",),
}
# Fargate: CPU units -> allowed memory range in MiB.
FARGATE_MEMORY = {
    256: (512, 2048),
    512: (1024, 4096),
    1024: (2048, 8192),
    2048: (4096, 16384),
    4096: (8192, 30720),
}
# Worker drain: on stop a worker lets its job run drain_seconds, then hands it back. The platform
# waits drain + margin before it kills the container (release, lineage flush and exit take time).
DEFAULT_DRAIN_SECONDS = 90
STOP_MARGIN_SECONDS = 15
FARGATE_MAX_STOP_TIMEOUT = 120  # ECS Fargate caps stopTimeout at 120 s
# Values that land in peyto.env: one line, no control characters, no comment marker.
ENV_VALUE = r"^[^\x00-\x1f\x7f#]*$"
EnvValue = Annotated[str, Field(pattern=ENV_VALUE)]
MIN_POSTGRES_MAJOR = 16
# Deployment tooling runs without psycopg, so it cannot import peyto.executor.port: this is that
# module's PROFILE_NAME_PATTERN (a test keeps the two equal).
PROFILE_NAME = r"^[a-z][a-z0-9-]{0,31}$"
FARGATE_UNITS_PER_CORE = 1024
MIB_PER_GIB = 1024
SINGLE_PORT_UNITS = ("api", "serve", "console", "mlflow")  # the dev stack publishes one port each


class ConfigError(ValueError):
    """The deployment file is missing, not YAML, or not a valid deployment."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Image(_Model):
    tag: str = Field(default="local", pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$")
    mlflow_tag: str = Field(default="3.18.0", pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$")
    repository: str | None = None  # aws: default is the ECR repository the module creates


class Secrets(_Model):
    store: Literal["none", "file", "keychain", "aws", "azure", "gcp"]
    dir: EnvValue = "secrets"  # file store: one file per secret
    namespace: str | None = None  # keychain service name; default peyto/<name>
    prefix: str | None = None  # aws: Secrets Manager name prefix; default peyto/<name>/


class Storage(_Model):
    """Where the compose targets keep their persistent data.

    ``data_dir`` unset leaves the volumes Docker-managed (named volumes). Set, each persistent
    volume is bound to ``<data_dir>/<volume>`` on the host.
    """

    data_dir: str | None = None

    @field_validator("data_dir")
    @classmethod
    def _absolute_plain_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.startswith("/"):
            raise ValueError(f"must be an absolute path (starts with /), got {value!r}")
        # Compose interpolates $ in values and a NUL cannot be a path
        if "$" in value or "\x00" in value or "\n" in value:
            raise ValueError("must not contain $, newline or NUL")
        path = PurePosixPath(value)
        if ".." in path.parts:
            raise ValueError("must not contain '..'")
        if path == PurePosixPath("/"):
            raise ValueError("must not be the filesystem root")
        return str(path)


class Unit(_Model):
    replicas: int = Field(default=1, ge=0, le=20)
    cpu: int = Field(default=512, ge=256)  # aws only: Fargate CPU units
    memory: int = Field(default=1024, ge=512)  # aws only: MiB


class WorkerUnit(Unit):
    # Seconds a stopping worker lets its running job finish before handing it back.
    drain_seconds: int = Field(default=DEFAULT_DRAIN_SECONDS, ge=0)

    @property
    def stop_timeout(self) -> int:
        """Seconds the platform waits after SIGTERM: the drain window plus a margin."""
        return self.drain_seconds + STOP_MARGIN_SECONDS


class Serve(Unit):
    enabled: bool = True
    # PEYTO_SERVE_SPECS: comma-separated spec names, or * for every stored spec
    specs: EnvValue = "*"


class Services(_Model):
    api: Unit = Unit()
    serve: Serve = Serve()
    console: Unit = Unit()
    worker_exp: WorkerUnit = WorkerUnit(cpu=1024, memory=4096)
    worker_inf: WorkerUnit = WorkerUnit(cpu=1024, memory=2048)
    monitor: Unit = Unit()
    mlflow: Unit = Unit()
    scheduler: Literal["builtin", "prefect", "off"] = "builtin"

    def units(self) -> dict[str, Unit]:
        """Scalable units under their compose/ECS service names, in a fixed order."""
        return {
            "api": self.api,
            "serve": self.serve,
            "console": self.console,
            "worker-exp": self.worker_exp,
            "worker-inf": self.worker_inf,
            "monitor": self.monitor,
            "mlflow": self.mlflow,
        }


class Profile(_Model):
    """The limits of one model run (a spec's ``model.compute`` names a profile).

    A profile with ``gpu > 0`` is isolated whatever ``isolated`` says (the executor applies it).
    """

    cpu: float = Field(default=1, gt=0)
    memory_mib: int = Field(default=2048, ge=256)
    gpu: int = Field(default=0, ge=0)
    wall_seconds: int = Field(default=21600, ge=60, le=7 * 86400)
    disk_gib: int = Field(default=21, ge=21, le=200)
    isolated: bool = False


class Models(_Model):
    """Where model runs happen: in the worker process, in Docker containers, or on ECS."""

    executor: Literal["inprocess", "docker", "ecs"] = "inprocess"
    network: Literal["endpoints", "nat"] = "endpoints"  # aws only: how model tasks reach ECR
    profiles: dict[str, Profile] = Field(default_factory=lambda: {"default": Profile()})
    # docker: fully qualified registry/path repositories the launcher may run images from
    allowed_repositories: tuple[str, ...] = ()
    run_dir_retention_hours: int = Field(default=24, ge=1)
    run_grace_seconds: int = Field(default=3600, ge=300)


class FrontDoor(_Model):
    host: str = LOCAL_HOST
    https_port: int = Field(
        default=8443, ge=1, le=65535
    )  # compose-cloud: Caddy's port, inside and out
    bind: EnvValue = "127.0.0.1"  # compose-cloud: host address Caddy publishes on


class Sso(_Model):
    provider: Literal["none", "dex", "cognito", "entra", "google"]


class Database(_Model):
    instance_class: str = "db.t4g.micro"
    storage_gb: int = Field(default=20, ge=20, le=65536)
    multi_az: bool = False


class Aws(_Model):
    region: str = Field(default="ca-central-1", pattern=r"^[a-z]{2}(-[a-z]+)+-\d$")
    # The ACM certificate of front_door.host. Without one, manage_dns lets the module request
    # the certificate and validate it through Route 53.
    certificate_arn: str | None = Field(default=None, pattern=r"^arn:aws[a-z-]*:acm:")
    manage_dns: bool = False  # Route 53 records and the ACM certificate are created by the module
    vpc_cidr: str = "10.40.0.0/16"
    # RDS engine major (or major.minor). The migrations need 16: --managed grants roles with
    # INHERIT and SET options.
    postgres_version: str = Field(default="16", pattern=r"^\d+(\.\d+)?$")
    azs: int = Field(default=2, ge=2, le=3)
    app_db: Database = Database()
    features_db: Database = Database()
    deletion_protection: bool = True

    @field_validator("vpc_cidr")
    @classmethod
    def _vpc_cidr_is_an_ipv4_network(cls, value: str) -> str:
        try:
            ipaddress.IPv4Network(value, strict=True)
        except ValueError:
            raise ValueError("must be an IPv4 network such as 10.40.0.0/16") from None
        return value

    @field_validator("postgres_version")
    @classmethod
    def _postgres_is_16_or_later(cls, value: str) -> str:
        if int(value.split(".")[0]) < MIN_POSTGRES_MAJOR:
            raise ValueError(f"must be {MIN_POSTGRES_MAJOR} or later")
        return value


class Azure(_Model):
    subscription_id: str
    location: str
    resource_group: str


class Gcp(_Model):
    project_id: str
    region: str


class DeployConfig(_Model):
    version: Literal[1]
    name: Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]{0,22}[a-z0-9]$")]
    target: Target
    image: Image = Image()
    models: Models = Models()
    secrets: Secrets
    storage: Storage = Storage()
    services: Services = Services()
    front_door: FrontDoor = FrontDoor()
    sso: Sso
    lineage: bool = True
    aws: Aws | None = None
    azure: Azure | None = None
    gcp: Gcp | None = None

    @model_validator(mode="after")
    def _fits_target(self) -> DeployConfig:
        problems = _target_problems(self)
        if problems:
            raise ValueError("; ".join(problems))
        return self

    @property
    def max_drain_seconds(self) -> int | None:
        """The longest drain window the target allows (aws: 105), or None when unlimited.

        Planned targets are None until they are designed.
        """
        if self.target == "aws":
            return FARGATE_MAX_STOP_TIMEOUT - STOP_MARGIN_SECONDS
        return None

    def drain_env(self) -> dict[str, str]:
        """What the monitor needs to judge job durations against the drain windows."""
        env = {
            "PEYTO_DRAIN_SECONDS_EXPERIMENT": str(self.services.worker_exp.drain_seconds),
            "PEYTO_DRAIN_SECONDS_INFERENCE": str(self.services.worker_inf.drain_seconds),
        }
        if self.max_drain_seconds is not None:
            env["PEYTO_DRAIN_MAX_SECONDS"] = str(self.max_drain_seconds)
        return env

    @property
    def secret_namespace(self) -> str:
        """Keychain service name holding this deployment's secrets."""
        return self.secrets.namespace or f"peyto/{self.name}"

    @property
    def secret_prefix(self) -> str:
        """Secrets Manager name prefix of this deployment's secrets."""
        return self.secrets.prefix or f"peyto/{self.name}/"


def _target_problems(c: DeployConfig) -> list[str]:
    problems: list[str] = []
    if c.secrets.store not in STORES[c.target]:
        allowed = ", ".join(STORES[c.target])
        problems.append(
            f"secrets.store {c.secrets.store!r} does not work with target {c.target!r} "
            f"(use {allowed})"
        )
    if c.sso.provider not in SSO[c.target]:
        allowed = ", ".join(SSO[c.target])
        problems.append(
            f"sso.provider {c.sso.provider!r} does not work with target {c.target!r} "
            f"(use {allowed})"
        )
    if c.storage.data_dir is not None and c.target not in COMPOSE_TARGETS:
        problems.append(
            "storage.data_dir works with the compose targets only "
            "(aws keeps its data in RDS, EFS and S3)"
        )
    if c.services.monitor.replicas > 1:
        problems.append("services.monitor.replicas: the monitor is a singleton (0 or 1)")
    problems.extend(_section_problems(c))
    problems.extend(_models_problems(c))
    if c.target in COMPOSE_TARGETS and not c.lineage:
        problems.append("compose targets always run Marquez; lineage: false is for aws")
    if c.target == "compose":
        for name in SINGLE_PORT_UNITS:
            if c.services.units()[name].replicas > 1:
                problems.append(
                    f"services.{name}.replicas > 1 needs target compose-cloud or aws "
                    "(the dev stack publishes one port per service)"
                )
    if c.target == "compose-cloud":
        if c.front_door.host != LOCAL_HOST:
            problems.append(
                f"front_door.host must be {LOCAL_HOST} for compose-cloud "
                "(the local certificate names it)"
            )
        if not c.services.serve.enabled:
            problems.append("services.serve.enabled: the cloud overlay always runs serve")
    if c.target == "aws":
        problems.extend(_aws_problems(c))
    return problems


def _repository_problem(entry: str) -> str | None:
    """Why ``entry`` is not a fully qualified ``registry/path`` repository, if it is not."""
    host, _, path = entry.partition("/")
    qualified = path and ("." in host or ":" in host or host == "localhost")
    if not qualified or "@" in entry or not re.match(r"^[a-z0-9][a-z0-9._/-]*$", path):
        return f"models.allowed_repositories: {entry!r} must be registry/path (fully qualified)"
    return None


def _models_problems(c: DeployConfig) -> list[str]:
    m = c.models
    problems: list[str] = []
    if m.executor == "docker" and c.target not in COMPOSE_TARGETS:
        problems.append("models.executor: docker works with the compose targets only")
    if m.executor == "ecs" and c.target != "aws":
        problems.append("models.executor: ecs works with target aws only")
    if "default" not in m.profiles:
        problems.append("models.profiles: a profile named default is required")
    problems.extend(
        f"models.profiles: name {name!r} must match {PROFILE_NAME}"
        for name in m.profiles
        if not re.match(PROFILE_NAME, name)
    )
    if m.network == "nat" and c.target in COMPOSE_TARGETS:
        problems.append("models.network: nat is for aws; compose models always run with no network")
    problems.extend(_repository_problems(c))
    if m.profiles:
        shortest = min(p.wall_seconds for p in m.profiles.values())
        if m.run_grace_seconds >= shortest:
            problems.append(
                f"models.run_grace_seconds: {m.run_grace_seconds} must stay below the shortest "
                f"profile wall_seconds ({shortest})"
            )
    if c.target == "aws":
        problems.extend(_aws_profile_problems(m))
    return problems


def _repository_problems(c: DeployConfig) -> list[str]:
    repos = c.models.allowed_repositories
    problems = [p for p in map(_repository_problem, repos) if p is not None]
    if c.models.executor == "docker" and not repos:
        problems.append("models.allowed_repositories: docker needs at least one repository")
    return problems


def _aws_profile_problems(m: Models) -> list[str]:
    problems: list[str] = []
    for name, profile in m.profiles.items():
        label = f"models.profiles.{name}"
        if profile.gpu > 0:
            problems.append(f"{label}.gpu: Fargate has no GPU; gpu profiles are compose-only")
        units = int(profile.cpu * FARGATE_UNITS_PER_CORE)
        if units not in FARGATE_MEMORY or units != profile.cpu * FARGATE_UNITS_PER_CORE:
            problems.append(
                f"{label}.cpu: Fargate takes {', '.join(map(str, FARGATE_MEMORY))} units"
            )
            continue
        low, high = FARGATE_MEMORY[units]
        if not low <= profile.memory_mib <= high:
            problems.append(f"{label}: Fargate cpu {profile.cpu} takes {low} to {high} MiB")
    return problems


def _section_problems(c: DeployConfig) -> list[str]:
    """Cloud sections belong to their own target only; azure and gcp must carry theirs."""
    sections = {"aws": c.aws, "azure": c.azure, "gcp": c.gcp}
    problems = [
        f"the {name} section only applies to target {name}"
        for name, section in sections.items()
        if section is not None and c.target != name
    ]
    if c.target in PLANNED_TARGETS and sections[c.target] is None:
        article = "an" if c.target == "azure" else "a"
        problems.append(f"target {c.target} needs {article} {c.target} section")
    return problems


def _aws_problems(c: DeployConfig) -> list[str]:
    problems: list[str] = []
    if c.aws is None:
        problems.append("target aws needs an aws section")
    elif c.aws.certificate_arn is None and not c.aws.manage_dns:
        problems.append("aws.certificate_arn is needed unless aws.manage_dns is true")
    if c.front_door.host in (LOCAL_HOST, "localhost") or "." not in c.front_door.host:
        problems.append("front_door.host must be a public name for target aws")
    if c.lineage:
        problems.append("lineage is not deployed on aws yet; set lineage: false")
    if c.services.scheduler == "prefect":
        problems.append("the prefect scheduler is not deployed on aws; use builtin or off")
    max_drain = c.max_drain_seconds or 0
    for name, unit in c.services.units().items():
        label = f"services.{name.replace('-', '_')}"
        if isinstance(unit, WorkerUnit) and unit.drain_seconds > max_drain:
            problems.append(
                f"{label}.drain_seconds: {unit.drain_seconds} is above {max_drain}; Fargate "
                f"caps stopTimeout at {FARGATE_MAX_STOP_TIMEOUT} s and the worker needs "
                f"{STOP_MARGIN_SECONDS} s after the drain (drain_seconds + "
                f"{STOP_MARGIN_SECONDS} <= {FARGATE_MAX_STOP_TIMEOUT})"
            )
        if unit.cpu not in FARGATE_MEMORY:
            allowed = ", ".join(map(str, FARGATE_MEMORY))
            problems.append(f"{label}: Fargate cpu must be one of {allowed}")
            continue
        low, high = FARGATE_MEMORY[unit.cpu]
        if not low <= unit.memory <= high:
            problems.append(f"{label}: Fargate cpu {unit.cpu} takes {low} to {high} MiB")
    return problems


def resolve_dir(folder: str | Path, root: Path) -> Path:
    """``folder`` as an absolute path: a relative one is relative to the repository ``root``.

    One rule for ``peyto-deploy`` and ``peyto-secrets``, so both mean the same folder.
    """
    path = Path(folder)
    return path if path.is_absolute() else root / path


def load_config(path: Path) -> DeployConfig:
    """Read and validate a deployment file.

    Args:
        path: The ``peyto.deploy.yaml`` to load.

    Returns:
        The validated deployment.

    Raises:
        ConfigError: Unreadable file, invalid YAML, or an invalid deployment. The message names
            fields, never the values found in the file.
    """
    try:
        raw = yaml.safe_load(path.read_text())
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror}") from None
    except yaml.MarkedYAMLError as exc:
        # The default message quotes the source line, which could hold a value: report only the
        # parser's short problem text and the position.
        mark = exc.problem_mark
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise ConfigError(f"{path} is not valid YAML{where}: {exc.problem}") from None
    except yaml.YAMLError:
        raise ConfigError(f"{path} is not valid YAML") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    try:
        return DeployConfig.model_validate(raw)
    except ValidationError as exc:
        lines = [f"{path} is not a valid deployment:"]
        for error in exc.errors():
            where = ".".join(str(part) for part in error["loc"]) or "(top level)"
            lines.append(f"  {where}: {error['msg']}")
        raise ConfigError("\n".join(lines)) from None
