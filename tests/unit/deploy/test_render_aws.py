"""Target aws: one ECS unit per compute unit, secrets as names only, golden-file tested."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from peyto.deploy.config import DeployConfig, load_config
from peyto.deploy.render import render
from peyto.secrets_cli.catalog import COMPOSE_SECRETS

ROOT = Path(__file__).resolve().parents[3]
CONFIG = load_config(ROOT / "deploy" / "examples" / "aws.peyto.deploy.yaml")
GoldenCheck = Callable[[str, dict[str, str]], None]  # the check_golden fixture
SERVICES = ["api", "console", "mlflow", "monitor", "scheduler", "serve", "worker-exp", "worker-inf"]
ONE_SHOTS = [
    "bootstrap-admin-key",
    "bootstrap-scheduler-key",
    "feast-apply",
    "load",
    "migrate-app",
    "migrate-features",
]


def _vars(config: DeployConfig = CONFIG) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(render(config)["terraform.tfvars.json"])
    return doc


def test_rendering_matches_the_golden_file(check_golden: GoldenCheck) -> None:
    check_golden("aws", render(CONFIG))


def test_rendering_is_deterministic() -> None:
    assert render(CONFIG) == render(CONFIG)


def test_every_compute_unit_is_its_own_service_or_one_shot() -> None:
    tfvars = _vars()
    assert sorted(tfvars["services"]) == SERVICES
    assert sorted(tfvars["one_shots"]) == ONE_SHOTS
    assert tfvars["services"]["api"]["replicas"] == 1  # lean by default
    assert tfvars["services"]["worker-exp"]["memory"] == 4096


def test_replicas_follow_the_deployment_file() -> None:
    services = CONFIG.services.model_copy(
        update={"api": CONFIG.services.api.model_copy(update={"replicas": 2})}
    )
    assert (
        _vars(CONFIG.model_copy(update={"services": services}))["services"]["api"]["replicas"] == 2
    )


def test_the_domain_region_and_certificate_reach_the_module() -> None:
    tfvars = _vars()
    assert tfvars["domain"] == "peyto.example.com"
    assert tfvars["region"] == "ca-central-1"
    assert tfvars["certificate_arn"].startswith("arn:aws:acm:ca-central-1:123456789012:")
    assert tfvars["manage_dns"] is False


def test_the_postgres_engine_version_reaches_the_module() -> None:
    assert _vars()["postgres_version"] == "16"


def test_managed_dns_needs_no_certificate_arn() -> None:
    assert CONFIG.aws is not None
    aws = CONFIG.aws.model_copy(update={"certificate_arn": None, "manage_dns": True})
    tfvars = _vars(CONFIG.model_copy(update={"aws": aws}))
    assert tfvars["certificate_arn"] is None
    assert tfvars["manage_dns"] is True


def test_secrets_are_names_and_every_name_is_declared() -> None:
    tfvars = _vars()
    used = {
        s
        for group in ("services", "one_shots")
        for unit in tfvars[group].values()
        for s in unit["secrets"].values()
    }
    assert used == set(tfvars["secret_names"])
    assert set(tfvars["secret_names"]) <= set(COMPOSE_SECRETS), "peyto-secrets cannot make it"
    assert tfvars["secret_prefix"] == "peyto/prod/"
    text = render(CONFIG)["terraform.tfvars.json"]
    assert not re.search(r"://[^@/\s\"]+:[^@/\s\"]+@", text), "a DSN with a password"


def test_only_the_one_shots_that_need_the_admin_get_its_password() -> None:
    tfvars = _vars()
    admin = {k for k, u in tfvars["one_shots"].items() if u["master_password"]}
    assert admin == {
        "migrate-app",
        "migrate-features",
        "bootstrap-admin-key",
        "bootstrap-scheduler-key",
    }
    assert not any(u["master_password"] for u in tfvars["services"].values())


def test_routes_and_sign_in() -> None:
    services = _vars()["services"]
    assert {k: u["route"] for k, u in services.items() if u["route"]} == {
        "api": "api",
        "serve": "serve",
        "console": "console",
        "mlflow": "mlflow",
    }
    assert {k for k, u in services.items() if u["sso"]} == {"console", "mlflow"}
    assert {k for k, u in services.items() if u["s3_artifacts"]} == {"mlflow"}


def test_the_console_verifies_the_alb_token_and_has_no_default_role() -> None:
    env = _vars()["services"]["console"]["environment"]
    assert env["PEYTO_CONSOLE_AUTH"] == "alb"
    assert env["PEYTO_CONSOLE_ALB_ARN"] == "{alb_arn}"
    assert env["PEYTO_CONSOLE_ALB_REGION"] == "ca-central-1"
    assert env["PEYTO_CONSOLE_COGNITO_ISSUER"] == "{cognito_issuer}"
    assert env["PEYTO_CONSOLE_COGNITO_CLIENT_ID"] == "{cognito_client_id}"
    assert "PEYTO_CONSOLE_DEFAULT_ROLE" not in env  # a user no group maps to is refused
    assert "PEYTO_CONSOLE_PROXY_TOKEN" not in _vars()["services"]["console"]["secrets"]


def test_mlflow_answers_the_alb_behind_its_static_prefix() -> None:
    mlflow = _vars()["services"]["mlflow"]
    command = mlflow["command"]
    hosts = command[command.index("--allowed-hosts") + 1].split(",")
    assert "peyto.example.com" in hosts
    assert "10.40.*" in hosts  # ALB health checks use the task's private IP as Host
    assert command[command.index("--cors-allowed-origins") + 1] == "https://peyto.example.com"
    assert mlflow["health_path"] == "/mlflow/health"


@pytest.mark.parametrize(
    ("cidr", "pattern"),
    [("10.40.0.0/16", "10.40.*"), ("172.16.0.0/12", "172.*"), ("10.0.0.0/8", "10.*")],
)
def test_the_vpc_host_pattern_follows_the_cidr(cidr: str, pattern: str) -> None:
    assert CONFIG.aws is not None
    aws = CONFIG.aws.model_copy(update={"vpc_cidr": cidr})
    command = _vars(CONFIG.model_copy(update={"aws": aws}))["services"]["mlflow"]["command"]
    assert pattern in command[command.index("--allowed-hosts") + 1].split(",")


def test_only_the_load_one_shot_reads_the_ingest_prefix() -> None:
    tfvars = _vars()
    assert {k for k, u in tfvars["one_shots"].items() if u["s3_ingest"]} == {"load"}
    assert not any(u["s3_ingest"] for u in tfvars["services"].values())
    load = tfvars["one_shots"]["load"]
    assert load["secrets"] == {"PEYTO_FEATURES_LOADER_DSN": "dsn_features_loader"}
    assert load["environment"]["PEYTO_FEATURE_SOURCE"] == "feast"
    assert load["environment"]["AWS_DEFAULT_REGION"] == "ca-central-1"
    assert not load["master_password"]


def test_rollouts_keep_capacity_and_workers_get_time_to_stop() -> None:
    tfvars = _vars()
    assert tfvars["rollout"] == {
        "minimum_healthy_percent": 100,
        "maximum_percent": 200,
        "health_check_grace_period_seconds": 60,
    }
    stop = {k: u["stop_timeout"] for k, u in tfvars["services"].items()}
    assert stop["worker-exp"] == stop["worker-inf"] == 105  # drain 90 + 15
    assert all(v is None for k, v in stop.items() if not k.startswith("worker"))


def test_scheduler_off_and_serve_disabled_drop_those_services() -> None:
    services = CONFIG.services.model_copy(
        update={
            "scheduler": "off",
            "serve": CONFIG.services.serve.model_copy(update={"enabled": False}),
        }
    )
    tfvars = _vars(CONFIG.model_copy(update={"services": services}))
    assert "scheduler" not in tfvars["services"] and "serve" not in tfvars["services"]


def test_each_service_gets_the_same_secrets_as_in_the_cloud_rehearsal(
    compose_cloud_services: dict[str, Any],
) -> None:
    """Parity: the `<VAR>_FILE` variables of compose-cloud are the `<VAR>` secrets on AWS."""
    aws = _vars()["services"]
    # D8 (no alert webhook) and the console: Caddy's proxy token is the ALB's signed header here
    not_on_aws = {"PEYTO_ALERT_WEBHOOK", "PEYTO_CONSOLE_PROXY_TOKEN"}
    for name in ("api", "serve", "console", "worker-exp", "worker-inf", "monitor", "scheduler"):
        env = compose_cloud_services[name].get("environment", {})
        expected = {k.removesuffix("_FILE") for k in env if k.endswith("_FILE")} - not_on_aws
        assert set(aws[name]["secrets"]) == expected, name


def test_the_builtin_scheduler_is_replaced_never_doubled() -> None:
    scheduler = _vars()["services"]["scheduler"]
    assert (scheduler["minimum_healthy_percent"], scheduler["maximum_percent"]) == (0, 100)


def test_other_units_take_the_default_rollout() -> None:
    units = {**_vars()["services"], **_vars()["one_shots"]}
    for name, unit in units.items():
        if name != "scheduler":
            assert unit["minimum_healthy_percent"] is None, name
            assert unit["maximum_percent"] is None, name


def test_the_stop_timeout_and_drain_env_follow_each_workers_drain_window() -> None:
    services = CONFIG.services.model_copy(
        update={
            "worker_exp": CONFIG.services.worker_exp.model_copy(update={"drain_seconds": 105}),
            "worker_inf": CONFIG.services.worker_inf.model_copy(update={"drain_seconds": 0}),
        }
    )
    tfvars = json.loads(
        render(CONFIG.model_copy(update={"services": services}))["terraform.tfvars.json"]
    )
    units = tfvars["services"]
    assert units["worker-exp"]["stop_timeout"] == 120
    assert units["worker-exp"]["environment"]["PEYTO_WORKER_DRAIN_SECONDS"] == "105"
    assert units["worker-inf"]["stop_timeout"] == 15
    assert units["worker-inf"]["environment"]["PEYTO_WORKER_DRAIN_SECONDS"] == "0"


def test_the_aws_monitor_gets_the_drain_windows_and_the_fargate_maximum() -> None:
    env = json.loads(render(CONFIG)["terraform.tfvars.json"])["services"]["monitor"]["environment"]
    assert env["PEYTO_DRAIN_SECONDS_EXPERIMENT"] == "90"
    assert env["PEYTO_DRAIN_SECONDS_INFERENCE"] == "90"
    assert env["PEYTO_DRAIN_MAX_SECONDS"] == "105"


ECS_CONFIG = load_config(ROOT / "deploy" / "examples" / "aws-ecs.peyto.deploy.yaml")


def test_ecs_rendering_matches_the_golden_file(check_golden: GoldenCheck) -> None:
    check_golden("aws-ecs", render(ECS_CONFIG))


def test_without_ecs_there_is_no_models_block_and_no_model_environment() -> None:
    tfvars = _vars()
    assert "models" not in tfvars
    for unit in tfvars["services"].values():
        assert not any(name.startswith("PEYTO_ECS_") for name in unit["environment"])
        assert "PEYTO_EXECUTOR" not in unit["environment"]


def test_ecs_renders_the_models_block() -> None:
    assert _vars(ECS_CONFIG)["models"] == {
        "network": "endpoints",
        "worker_units": ["worker-exp", "worker-inf"],
        "repository": None,
    }


def test_ecs_nat_network_reaches_the_module() -> None:
    models = ECS_CONFIG.models.model_copy(update={"network": "nat"})
    assert _vars(ECS_CONFIG.model_copy(update={"models": models}))["models"]["network"] == "nat"


def test_ecs_workers_get_the_executor_environment() -> None:
    services = _vars(ECS_CONFIG)["services"]
    for name in ("worker-exp", "worker-inf"):
        env = services[name]["environment"]
        assert env["PEYTO_EXECUTOR"] == "ecs"
        assert env["PEYTO_ECS_CLUSTER"] == "{cluster_name}"
        assert env["PEYTO_ECS_SUBNETS"] == "{models_subnets}"
        assert env["PEYTO_ECS_SECURITY_GROUP"] == "{models_sg}"
        assert env["PEYTO_ECS_EXECUTION_ROLE_ARN"] == "{model_execution_role}"
        assert env["PEYTO_ECS_EFS_ID"] == "{runs_efs}"
        assert env["PEYTO_ECS_LOG_GROUP"] == "{models_log_group}"
        assert env["PEYTO_ECS_REGION"] == "ca-central-1"
        assert env["PEYTO_RUNS_DIR"] == "/var/lib/peyto/runs"
        assert env["PEYTO_DEPLOYMENT"] == "prod"
        assert env["PEYTO_RUN_DIR_RETENTION_HOURS"] == "24"
        assert env["PEYTO_RUN_GRACE_SECONDS"] == "3600"
        assert set(json.loads(env["PEYTO_EXECUTOR_PROFILES"])) == {"default", "large"}


def test_ecs_api_knows_the_backend_and_the_profiles_and_other_units_nothing() -> None:
    services = _vars(ECS_CONFIG)["services"]
    api = services["api"]["environment"]
    assert api["PEYTO_EXECUTOR_BACKEND"] == "ecs"
    assert "PEYTO_EXECUTOR_PROFILES" in api
    for name in ("serve", "console", "mlflow", "scheduler"):
        assert "PEYTO_EXECUTOR" not in services[name]["environment"]
        assert "PEYTO_EXECUTOR_BACKEND" not in services[name]["environment"]


def test_ecs_monitor_knows_the_backend_and_the_profiles() -> None:
    env = _vars(ECS_CONFIG)["services"]["monitor"]["environment"]
    assert env["PEYTO_EXECUTOR_BACKEND"] == "ecs"
    assert set(json.loads(env["PEYTO_EXECUTOR_PROFILES"])) == {"default", "large"}
    assert "PEYTO_EXECUTOR" not in env  # the monitor runs no models itself


def test_ecs_needs_no_new_secret() -> None:
    assert _vars(ECS_CONFIG)["secret_names"] == _vars()["secret_names"]
    assert "launcher_token" not in render(ECS_CONFIG)["terraform.tfvars.json"]
