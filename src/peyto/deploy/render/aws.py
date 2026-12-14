"""Target ``aws``: ``terraform.tfvars.json`` for the OpenTofu module in ``deploy/aws``.

The module is generic. It creates one ECS service per entry of ``services`` and one task
definition per entry of ``one_shots``. This file decides what each unit runs, with which plain
environment and which secrets. Secrets are names only; the module turns a name into the ARN
of ``<secret_prefix><name>``. Values known only after apply are placeholders the module
substitutes in environment and command strings: ``{app_db_host}``, ``{features_db_host}``,
``{artifacts_bucket}``, ``{alb_arn}``, ``{cognito_issuer}`` and ``{cognito_client_id}``. With
``models.executor: ecs`` the workers also use ``{cluster_name}``, ``{models_subnets}``,
``{models_sg}``, ``{model_execution_role}``, ``{runs_efs}`` and ``{models_log_group}``, and the
tfvars carry a ``models`` block (without it ``models`` is unset and the module makes nothing).
"""

from __future__ import annotations

import ipaddress
import json
from collections.abc import Mapping, Sequence
from typing import Any

from peyto.deploy.config import DeployConfig
from peyto.deploy.render.compose import profiles_json
from peyto.secrets_cli.catalog import APP_DB, APP_ROLES, FEATURE_ROLES, FEATURES_DB

__all__ = ["ROLLOUT", "SINGLETON_ROLLOUT", "render_aws"]

ADMIN_USER = "peyto_admin"  # RDS master user; password: the RDS-managed secret (PGPASSWORD)
ADMIN_DSN = {
    "app": f"postgresql://{ADMIN_USER}@{{app_db_host}}:5432/{APP_DB}?sslmode=require",
    "features": f"postgresql://{ADMIN_USER}@{{features_db_host}}:5432/{FEATURES_DB}?sslmode=require",
}
MLFLOW_URI = "http://mlflow:5000/mlflow"  # Service Connect name, MLflow's static prefix
WORKDIR = "/var/lib/peyto/work"  # scratch only
RUNS_DIR = "/var/lib/peyto/runs"  # the workers' EFS mount (models.executor: ecs)
MODEL_WORKERS = ("worker-exp", "worker-inf")  # the units whose task role may start model tasks
ONE_SHOT_SIZE = {"replicas": 0, "cpu": 512, "memory": 1024}
# Gradual updates: a new task must be healthy before an old one stops, so capacity never drops
# during a deployment. The grace period covers the start of a service behind a load balancer.
ROLLOUT = {
    "minimum_healthy_percent": 100,
    "maximum_percent": 200,
    "health_check_grace_period_seconds": 60,
}
# A unit that must never run twice at once (the builtin scheduler) is stopped before its
# replacement starts, so a deployment has a short gap and never an overlap.
SINGLETON_ROLLOUT = {"minimum_healthy_percent": 0, "maximum_percent": 100}
SCHEDULER_SIZE = {"replicas": 1, "cpu": 256, "memory": 512}


def _feast(user: str) -> dict[str, str]:
    return {
        "FEAST_PG_HOST": "{features_db_host}",
        "FEAST_PG_PORT": "5432",
        "FEAST_PG_DB": FEATURES_DB,
        "FEAST_PG_USER": user,
        "FEAST_PG_SSLMODE": "require",
    }


def _unit(
    command: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    secrets: Mapping[str, str] | None = None,
    image: str = "platform",
    port: int | None = None,
    health: str | None = None,
    route: str | None = None,
    sso: bool = False,
    s3: bool = False,
    ingest: bool = False,
    master: str | None = None,
    stop_timeout: int | None = None,
    rollout: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "command": list(command),
        "environment": dict(env or {}),
        "secrets": dict(secrets or {}),
        "image": image,
        "port": port,
        "health_path": health,
        "route": route,
        "sso": sso,
        "s3_artifacts": s3,
        "s3_ingest": ingest,
        "master_password": master,
        "stop_timeout": stop_timeout,
        # null takes the deployment's `rollout` default
        "minimum_healthy_percent": (rollout or {}).get("minimum_healthy_percent"),
        "maximum_percent": (rollout or {}).get("maximum_percent"),
    }


def _vpc_hosts(vpc_cidr: str) -> str:
    """A Host pattern for the VPC's private IPs, e.g. ``10.40.*`` for ``10.40.0.0/16``.

    The ALB's health checks send the task's private IP as Host, and MLflow's ``--allowed-hosts``
    check would answer them 400. Drop this pattern if MLflow ever exempts ``/health``.
    """
    network = ipaddress.ip_network(vpc_cidr)
    octets = str(network.network_address).split(".")[: max(1, network.prefixlen // 8)]
    return ".".join(octets) + ".*"


def _mlflow_command(c: DeployConfig, vpc_cidr: str) -> list[str]:
    host = c.front_door.host
    allowed = f"mlflow:5000,mlflow,localhost:5000,{host},{_vpc_hosts(vpc_cidr)}"
    return [
        *("mlflow", "server", "--host", "0.0.0.0", "--port", "5000"),
        *("--artifacts-destination", "s3://{artifacts_bucket}/artifacts"),
        *("--serve-artifacts", "--static-prefix", "/mlflow"),
        *("--allowed-hosts", allowed),
        *("--cors-allowed-origins", f"https://{host}"),
    ]


def _console(region: str) -> dict[str, Any]:
    # No PEYTO_CONSOLE_DEFAULT_ROLE: a user no Cognito group maps to a role for is refused.
    env = {
        "PEYTO_CONSOLE_AUTH": "alb",
        "PEYTO_CONSOLE_ALB_ARN": "{alb_arn}",
        "PEYTO_CONSOLE_ALB_REGION": region,
        "PEYTO_CONSOLE_COGNITO_ISSUER": "{cognito_issuer}",
        "PEYTO_CONSOLE_COGNITO_CLIENT_ID": "{cognito_client_id}",
    }
    return _unit(
        ["peyto-console", "--host", "0.0.0.0", "--port", "8002"],
        env=env,
        secrets={"PEYTO_CONSOLE_DSN": "dsn_console"},
        port=8002,
        health="/healthz",
        route="console",
        sso=True,
    )


def _services(c: DeployConfig, region: str, vpc_cidr: str) -> dict[str, dict[str, Any]]:
    registry = {"PEYTO_REGISTRY": "mlflow", "MLFLOW_TRACKING_URI": MLFLOW_URI}
    worker = {
        "PEYTO_FEATURE_SOURCE": "feast",
        **_feast("feast_worker"),
        **registry,
        "PEYTO_WORKDIR": WORKDIR,
        "PEYTO_IMAGE_TAG": c.image.tag,
    }
    feast_worker_pw = {"FEAST_PG_PW": "role_password_feast_worker"}
    units = {
        "api": _unit(
            ["peyto-api", "--host", "0.0.0.0", "--port", "8000"],
            env=registry,
            secrets={"PEYTO_API_DSN": "dsn_api"},
            port=8000,
            health="/healthz",
            route="api",
        ),
        "serve": _unit(
            ["peyto-serve", "--host", "0.0.0.0", "--port", "8001"],
            env={**registry, **_feast("feast_serve"), "PEYTO_SERVE_SPECS": c.services.serve.specs},
            secrets={
                "PEYTO_SERVE_DSN": "dsn_serve",
                "FEAST_PG_PW": "role_password_feast_serve",
            },
            port=8001,
            health="/healthz",
            route="serve",
        ),
        "console": _console(region),
        "worker-exp": _unit(
            ["peyto-worker", "--queue", "experiment"],
            env={**worker, "PEYTO_WORKER_DRAIN_SECONDS": str(c.services.worker_exp.drain_seconds)},
            secrets={"PEYTO_APP_DSN": "dsn_exp", **feast_worker_pw},
            stop_timeout=c.services.worker_exp.stop_timeout,
        ),
        "worker-inf": _unit(
            ["peyto-worker", "--queue", "inference"],
            env={**worker, "PEYTO_WORKER_DRAIN_SECONDS": str(c.services.worker_inf.drain_seconds)},
            secrets={"PEYTO_APP_DSN": "dsn_inf", **feast_worker_pw},
            stop_timeout=c.services.worker_inf.stop_timeout,
        ),
        "monitor": _unit(
            ["peyto-monitor", "--config", "/etc/peyto/monitoring.yaml"],
            env={
                **worker,
                "PEYTO_AUTO_PROMOTION": "1",
                "PEYTO_MONITOR_ONLINE_USER": "feast_worker",
                **c.drain_env(),
            },
            secrets={
                "PEYTO_MONITOR_DSN": "dsn_monitor",
                "PEYTO_MONITOR_API_DSN": "dsn_monitor_api",
                **feast_worker_pw,
            },
        ),
        "mlflow": _unit(
            _mlflow_command(c, vpc_cidr),
            image="mlflow",
            secrets={"MLFLOW_BACKEND_STORE_URI": "dsn_mlflow_backend"},
            port=5000,
            health="/mlflow/health",
            route="mlflow",
            sso=True,
            s3=True,
        ),
    }
    for name, size in c.services.units().items():
        units[name].update(replicas=size.replicas, cpu=size.cpu, memory=size.memory)
    if not c.services.serve.enabled:
        del units["serve"]
    if c.services.scheduler == "builtin":
        units["scheduler"] = (
            _unit(
                [
                    *("peyto-scheduler", "--api", "http://api:8000"),
                    *("--key-file", "/var/lib/peyto/scheduler/key"),
                    *("--state", "/var/lib/peyto/scheduler/state.json"),
                ],
                env={"PEYTO_SCHEDULER_MODE": "builtin"},
                secrets={"PEYTO_SCHEDULER_KEY": "scheduler_api_key"},
                rollout=SINGLETON_ROLLOUT,
            )
            | SCHEDULER_SIZE
        )
    if c.models.executor == "ecs":
        _add_models(units, c, region)
    return units


def _models_env(c: DeployConfig, region: str) -> dict[str, dict[str, str]]:
    """Environment added to the workers and the api for ``models.executor: ecs``.

    The ``{...}`` values are placeholders the module fills in after apply.
    """
    shared = {"PEYTO_EXECUTOR_PROFILES": profiles_json(c), "PEYTO_DEPLOYMENT": c.name}
    worker = {
        **shared,
        "PEYTO_EXECUTOR": "ecs",
        "PEYTO_ECS_CLUSTER": "{cluster_name}",
        "PEYTO_ECS_SUBNETS": "{models_subnets}",
        "PEYTO_ECS_SECURITY_GROUP": "{models_sg}",
        "PEYTO_ECS_EXECUTION_ROLE_ARN": "{model_execution_role}",
        "PEYTO_ECS_EFS_ID": "{runs_efs}",
        "PEYTO_ECS_LOG_GROUP": "{models_log_group}",
        "PEYTO_ECS_REGION": region,
        "PEYTO_RUNS_DIR": RUNS_DIR,
        "PEYTO_RUN_DIR_RETENTION_HOURS": str(c.models.run_dir_retention_hours),
        "PEYTO_RUN_GRACE_SECONDS": str(c.models.run_grace_seconds),
    }
    return {"worker": worker, "api": {**shared, "PEYTO_EXECUTOR_BACKEND": "ecs"}}


def _add_models(units: dict[str, dict[str, Any]], c: DeployConfig, region: str) -> None:
    env = _models_env(c, region)
    for name in MODEL_WORKERS:
        units[name]["environment"].update(env["worker"])
    for name in ("api", "monitor"):  # they place work the workers run
        units[name]["environment"].update(env["api"])


def _role_passwords(roles: Sequence[str]) -> dict[str, str]:
    return {f"PEYTO_ROLE_PASSWORD_{role.upper()}": f"role_password_{role}" for role in roles}


def _one_shots(region: str) -> dict[str, dict[str, Any]]:
    app_admin = {"PEYTO_MIGRATE_APP_DSN": ADMIN_DSN["app"]}
    shots = {
        "migrate-app": _unit(
            ["peyto-migrate", "--dir", "migrations", "--managed", "--set-passwords", *APP_ROLES],
            env=app_admin,
            secrets=_role_passwords(APP_ROLES),
            master="app",
        ),
        "migrate-features": _unit(
            ["peyto-migrate", "--dir", "features", "--managed", "--set-passwords", *FEATURE_ROLES],
            env={"PEYTO_MIGRATE_FEATURES_DSN": ADMIN_DSN["features"]},
            secrets=_role_passwords(FEATURE_ROLES),
            master="features",
        ),
        "bootstrap-admin-key": _unit(
            ["peyto-api", "bootstrap-key"],
            env=app_admin,
            secrets={"PEYTO_BOOTSTRAP_KEY": "bootstrap_admin_key"},
            master="app",
        ),
        "bootstrap-scheduler-key": _unit(
            ["peyto-api", "bootstrap-key", "--roles", "service"],
            env={**app_admin, "PEYTO_BOOTSTRAP_PRINCIPAL": "scheduler"},
            secrets={"PEYTO_BOOTSTRAP_KEY": "scheduler_api_key"},
            master="app",
        ),
        "feast-apply": _unit(
            ["peyto-feast-apply"],
            env=_feast("feast"),
            secrets={"FEAST_PG_PW": "role_password_feast"},
        ),
        # On demand: run-task --overrides gives the real command, e.g. peyto-load --dataset d
        # --file s3://<bucket>/ingest/obs.parquet --loaded-at 2026-12-10T00:00:00Z.
        "load": _unit(
            ["peyto-load", "--help"],
            env={"PEYTO_FEATURE_SOURCE": "feast", "AWS_DEFAULT_REGION": region},
            secrets={"PEYTO_FEATURES_LOADER_DSN": "dsn_features_loader"},
            ingest=True,
        ),
    }
    for unit in shots.values():
        unit.update(ONE_SHOT_SIZE)
    return shots


def render_aws(c: DeployConfig) -> dict[str, str]:
    """``terraform.tfvars.json``: sorted keys, two-space indent, trailing newline.

    Args:
        c: A deployment with ``target: aws``.

    Returns:
        ``{"terraform.tfvars.json": text}``. The text holds secret names, never values.

    Raises:
        ValueError: The deployment has no ``aws`` section (the model rejects that already).
    """
    if c.aws is None:
        raise ValueError("target aws needs an aws section")
    services = _services(c, c.aws.region, c.aws.vpc_cidr)
    shots = _one_shots(c.aws.region)
    names = sorted(
        {s for u in (*services.values(), *shots.values()) for s in u["secrets"].values()}
    )
    doc: dict[str, Any] = {
        "name": c.name,
        "region": c.aws.region,
        "domain": c.front_door.host,
        "certificate_arn": c.aws.certificate_arn,
        "manage_dns": c.aws.manage_dns,
        "postgres_version": c.aws.postgres_version,
        "vpc_cidr": c.aws.vpc_cidr,
        "azs": c.aws.azs,
        "deletion_protection": c.aws.deletion_protection,
        "image_repository": c.image.repository,
        "image_tag": c.image.tag,
        "mlflow_image_tag": c.image.mlflow_tag,
        "app_db": c.aws.app_db.model_dump(),
        "features_db": c.aws.features_db.model_dump(),
        "secret_prefix": c.secret_prefix,
        "secret_names": names,
        "rollout": ROLLOUT,
        "services": services,
        "one_shots": shots,
    }
    if c.models.executor == "ecs":
        doc["models"] = {
            "network": c.models.network,
            "worker_units": list(MODEL_WORKERS),
            "repository": None,
        }
    return {"terraform.tfvars.json": json.dumps(doc, indent=2, sort_keys=True) + "\n"}
