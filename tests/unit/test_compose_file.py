"""Static checks of compose.yaml (and `docker compose config` when Docker is available)."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ROOT / "compose.yaml"
DSN_VARS = {
    "api": "PEYTO_API_DSN",
    "worker-exp": "PEYTO_APP_DSN",
    "worker-inf": "PEYTO_APP_DSN",
    "console": "PEYTO_CONSOLE_DSN",
    "serve": "PEYTO_SERVE_DSN",
    "monitor": "PEYTO_MONITOR_DSN",
}
EXPECTED_SERVICES = {
    "postgres", "feast-db", "migrate", "feast-apply", "mlflow", "api", "worker-exp", "worker-inf",
    "console", "serve", "monitor", "scheduler", "marquez", "marquez-db", "marquez-web",
}  # fmt: skip
LINEAGE_EMITTERS = ("api", "worker-exp", "worker-inf", "monitor")
OPT_IN_PROFILES = {
    "serve": ["serve"],
    "marquez-web": ["lineage-ui"],
    "prefect-server": ["prefect"],
    "prefect-scheduler": ["prefect"],
    "registry": ["registry"],
    "model-launcher": ["executor"],
}


@pytest.fixture(scope="module")
def services() -> dict[str, dict[str, Any]]:
    loaded = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    return dict(loaded["services"])


def _env(service: dict[str, Any]) -> dict[str, str]:
    return {k: str(v) for k, v in service.get("environment", {}).items()}


def test_expected_services_exist(services: dict[str, dict[str, Any]]) -> None:
    assert set(services) >= EXPECTED_SERVICES


@pytest.mark.parametrize(("name", "var"), sorted(DSN_VARS.items()))
def test_each_database_service_has_its_own_dsn(
    services: dict[str, dict[str, Any]], name: str, var: str
) -> None:
    assert _env(services[name]).get(var, "").startswith("postgresql://")


def test_dsns_are_not_shared_and_use_distinct_roles(
    services: dict[str, dict[str, Any]],
) -> None:
    roles = {n: _env(services[n])[v].split("://")[1].split("@")[0] for n, v in DSN_VARS.items()}
    assert roles == {
        "api": "api_role",
        "worker-exp": "exp_role",
        "worker-inf": "inf_role",
        "console": "console_role",
        "serve": "serve_role",
        "monitor": "monitor_role",
    }


@pytest.mark.parametrize("name", ["worker-exp", "worker-inf"])
def test_workers_never_get_the_api_role_and_read_features_separately(
    services: dict[str, dict[str, Any]], name: str
) -> None:
    env = _env(services[name])
    assert "api_role" not in " ".join(env.values())
    assert "PEYTO_API_DSN" not in env
    assert env["PEYTO_FEATURE_SOURCE"] == "feast"
    assert (env["FEAST_PG_HOST"], env["FEAST_PG_USER"]) == ("feast-db", "feast_worker")
    assert "@postgres:" in env["PEYTO_APP_DSN"]


def test_serve_reads_features_as_its_own_read_only_login(
    services: dict[str, dict[str, Any]],
) -> None:
    env = _env(services["serve"])
    assert (env["FEAST_PG_HOST"], env["FEAST_PG_USER"]) == ("feast-db", "feast_serve")
    assert "@postgres:" in env["PEYTO_SERVE_DSN"]
    assert "api_role" not in " ".join(env.values())
    assert "PEYTO_API_DSN" not in env and "PEYTO_FEATURE_SOURCE" not in env
    assert services["serve"]["ports"] == ["127.0.0.1:8001:8001"]
    assert services["serve"]["command"][0] == "peyto-serve"
    deps = services["serve"]["depends_on"]
    assert deps["feast-apply"]["condition"] == "service_completed_successfully"


def test_monitor_runs_both_loops_with_its_own_login_and_read_only_online_access(
    services: dict[str, dict[str, Any]],
) -> None:
    monitor = services["monitor"]
    env = _env(monitor)
    assert monitor["command"][:2] == ["peyto-monitor", "--config"]
    assert "@postgres:" in env["PEYTO_MONITOR_DSN"]
    # Offline history for evaluate/skew as the workers' login; online reads as feast_serve.
    assert (env["FEAST_PG_HOST"], env["FEAST_PG_USER"]) == ("feast-db", "feast_worker")
    assert env["PEYTO_MONITOR_ONLINE_USER"] == "feast_serve"
    assert env["PEYTO_ALERT_WEBHOOK"].startswith("${PEYTO_ALERT_WEBHOOK")
    assert env["PEYTO_AUTO_PROMOTION"].startswith("${PEYTO_AUTO_PROMOTION")
    # Decay retrain and auto-promotion act as the API's role, and need the registry.
    assert env["PEYTO_MONITOR_API_DSN"].split("://")[1].split("@")[0] == "api_role"
    assert env["PEYTO_REGISTRY"] == "mlflow"
    deps = monitor["depends_on"]
    assert deps["feast-apply"]["condition"] == "service_completed_successfully"
    assert any("monitoring.yaml" in str(v) for v in monitor["volumes"])


def test_scheduler_only_talks_to_the_api_with_its_own_key(
    services: dict[str, dict[str, Any]],
) -> None:
    scheduler = services["scheduler"]
    env = _env(scheduler)
    command = scheduler["command"]
    assert command[0] == "peyto-scheduler"
    assert command[command.index("--api") + 1] == "http://api:8000"
    # No database, feature store or registry access: the API is its only dependency.
    assert not [k for k in env if k.endswith("DSN") or k.startswith(("FEAST_", "PEYTO_REGISTRY"))]
    assert env["PEYTO_SCHEDULER_KEY"].startswith("${PEYTO_SCHEDULER_KEY")
    key_file = command[command.index("--key-file") + 1]
    assert any(str(v).endswith(key_file.rsplit("/", 1)[0]) for v in scheduler["volumes"])
    assert scheduler["depends_on"]["api"]["condition"] == "service_healthy"


def test_only_serve_the_lineage_ui_and_prefect_are_opt_in_through_compose_profiles(
    services: dict[str, dict[str, Any]],
) -> None:
    # serve exits 2 without PEYTO_SERVE_SPECS, so a plain `docker compose up` must not start it.
    # Marquez itself is always on; only its web UI is optional.
    assert {n: s["profiles"] for n, s in services.items() if "profiles" in s} == OPT_IN_PROFILES


def test_marquez_is_always_on_with_its_own_postgres_and_a_healthcheck(
    services: dict[str, dict[str, Any]],
) -> None:
    marquez, db = services["marquez"], services["marquez-db"]
    assert "profiles" not in marquez and "profiles" not in db
    assert marquez["image"].startswith("marquezproject/marquez:")
    env = _env(marquez)
    assert env["POSTGRES_HOST"] == "marquez-db"  # its own server, not the platform Postgres
    assert env["POSTGRES_DB"] == "marquez"
    assert marquez["ports"] == ["127.0.0.1:5002:5000"]  # MLflow keeps host port 5000
    assert marquez["healthcheck"]["test"][-1].endswith("5001/healthcheck > /dev/null")
    assert marquez["depends_on"]["marquez-db"]["condition"] == "service_healthy"
    assert "healthcheck" in db
    assert any("marquez.yml" in str(v) for v in marquez["volumes"])
    web = services["marquez-web"]
    assert _env(web)["MARQUEZ_HOST"] == "marquez"
    assert web["depends_on"]["marquez"]["condition"] == "service_healthy"


@pytest.mark.parametrize("name", LINEAGE_EMITTERS)
def test_emitting_services_send_openlineage_to_marquez_without_waiting_for_its_health(
    services: dict[str, dict[str, Any]], name: str
) -> None:
    env = _env(services[name])
    assert env["OPENLINEAGE_URL"] == "http://marquez:5000"
    assert env["OPENLINEAGE_NAMESPACE"].startswith("${OPENLINEAGE_NAMESPACE")
    # lineage never blocks startup: the dependency, if any, is only "started"
    marquez = services[name]["depends_on"].get("marquez")
    assert marquez is None or marquez["condition"] == "service_started"


def test_the_builtin_and_the_prefect_scheduler_cannot_both_run(
    services: dict[str, dict[str, Any]],
) -> None:
    assert _env(services["scheduler"])["PEYTO_SCHEDULER_MODE"].startswith("${PEYTO_SCHEDULER_MODE")
    assert _env(services["prefect-scheduler"])["PEYTO_SCHEDULER_MODE"] == (
        "${PEYTO_SCHEDULER_MODE:-}"
    )
    assert services["scheduler"]["restart"] == "on-failure"  # a refusal (exit 0) stays down


def test_services_that_do_not_emit_get_no_openlineage_settings(
    services: dict[str, dict[str, Any]],
) -> None:
    for name in ("serve", "console", "migrate", "feast-apply"):
        assert not [k for k in _env(services[name]) if k.startswith("OPENLINEAGE_")]


def test_workers_run_their_own_queue(services: dict[str, dict[str, Any]]) -> None:
    assert services["worker-exp"]["command"][-1] == "experiment"
    assert services["worker-inf"]["command"][-1] == "inference"


def test_api_gets_no_feature_store_credentials(services: dict[str, dict[str, Any]]) -> None:
    env = _env(services["api"])
    assert not [k for k in env if k.startswith(("FEAST_", "PEYTO_FEATURE"))]
    assert "feast-db" not in " ".join(env.values())


def test_feast_apply_runs_after_migrate_with_its_own_role(
    services: dict[str, dict[str, Any]],
) -> None:
    apply = services["feast-apply"]
    assert apply["depends_on"]["migrate"]["condition"] == "service_completed_successfully"
    assert _env(apply)["FEAST_PG_USER"] == "feast"
    for name in ("worker-exp", "worker-inf"):
        deps = services[name]["depends_on"]
        assert deps["feast-apply"]["condition"] == "service_completed_successfully"


def test_services_wait_for_migrations(services: dict[str, dict[str, Any]]) -> None:
    for name in ("api", "console"):
        assert (
            services[name]["depends_on"]["migrate"]["condition"] == "service_completed_successfully"
        )
    assert set(services["migrate"]["depends_on"]) == {"postgres", "feast-db"}


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker not installed")
def test_docker_compose_config_validates() -> None:
    probe = subprocess.run(["docker", "compose", "version"], capture_output=True, check=False)
    if probe.returncode != 0:
        pytest.skip("docker compose unavailable")
    result = subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE), "config", "-q"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker not installed")
def test_docker_compose_config_validates_with_the_serve_and_lineage_ui_profiles() -> None:
    probe = subprocess.run(["docker", "compose", "version"], capture_output=True, check=False)
    if probe.returncode != 0:
        pytest.skip("docker compose unavailable")
    result = subprocess.run(
        [
            *("docker", "compose", "-f", str(COMPOSE)),
            *("--profile", "serve", "--profile", "lineage-ui", "config", "-q"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name", ["api", "worker-exp", "worker-inf", "serve", "monitor"])
def test_registry_env_is_shared_by_api_and_workers(
    services: dict[str, dict[str, Any]], name: str
) -> None:
    env = _env(services[name])
    assert env["PEYTO_REGISTRY"] == "mlflow"
    assert env["MLFLOW_TRACKING_URI"] == "http://mlflow:5000"


def test_marquez_config_reads_every_env_name_compose_sets() -> None:
    config = (ROOT / "deploy" / "marquez.yml").read_text(encoding="utf-8")
    services = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]
    for name in _env(services["marquez"]):
        if name != "MARQUEZ_CONFIG":  # read by the image's entrypoint, not the config
            assert f"${{{name}:-" in config, name
    assert yaml.safe_load(config)["search"] == {"enabled": False}


HEALTH_PATHS = {
    "api": ("8000", "/healthz"),
    "serve": ("8001", "/healthz"),
    "console": ("8002", "/healthz"),
    "mlflow": ("5000", "/health"),
}


@pytest.mark.parametrize(("name", "target"), sorted(HEALTH_PATHS.items()))
def test_long_running_services_have_a_python_healthcheck_on_their_own_port(
    services: dict[str, dict[str, Any]], name: str, target: tuple[str, str]
) -> None:
    test = services[name]["healthcheck"]["test"]
    assert test[:3] == ["CMD", "python", "-c"]
    assert f"localhost:{target[0]}{target[1]}" in test[3]


@pytest.mark.parametrize("name", ["api", "worker-exp", "worker-inf", "monitor", "serve"])
def test_services_that_use_the_registry_wait_for_a_healthy_mlflow(
    services: dict[str, dict[str, Any]], name: str
) -> None:
    assert services[name]["depends_on"]["mlflow"]["condition"] == "service_healthy"


def test_mlflow_is_built_from_its_own_dockerfile_and_installs_nothing_at_start(
    services: dict[str, dict[str, Any]],
) -> None:
    mlflow = services["mlflow"]
    assert mlflow["build"]["context"] == "./deploy/mlflow"
    assert "pip" not in " ".join(mlflow["command"])
    dockerfile = (ROOT / "deploy" / "mlflow" / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG MLFLOW_VERSION=3.18.0" in dockerfile
    assert "psycopg2-binary" in dockerfile and "boto3" in dockerfile
    assert "peyto.localhost" in " ".join(mlflow["command"])


def test_the_pinned_mlflow_server_matches_the_locked_client() -> None:
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "mlflow"\nversion = "3.18.0"' in lock


def test_serve_gives_up_after_a_bounded_number_of_restarts(
    services: dict[str, dict[str, Any]],
) -> None:
    assert services["serve"]["restart"] == "on-failure:5"


def _interpolate(value: str) -> str:
    """Resolve ``${NAME:-default}`` as compose does with nothing set in the shell or .env."""
    return re.sub(r"\$\{[A-Za-z_0-9]+:?-([^}]*)\}", r"\1", value)


@pytest.mark.parametrize("name", ["scheduler", "prefect-scheduler"])
def test_scheduler_environment_passes_apply_secrets(
    services: dict[str, dict[str, Any]], name: str
) -> None:
    from peyto.config.secrets import apply_secrets

    env = {k: _interpolate(v) for k, v in _env(services[name]).items()}
    apply_secrets(env)  # must not raise: no name is set both plainly and through _FILE/_SECRET


def test_base_file_has_no_start_interval_so_it_runs_on_older_engines(
    services: dict[str, dict[str, Any]],
) -> None:
    # start_interval needs Docker Engine >= 25: only compose.cloud.yaml sets it
    for name, service in services.items():
        assert "start_interval" not in service.get("healthcheck", {}), name


def test_local_registry_listens_on_loopback_only(services: dict[str, dict[str, Any]]) -> None:
    ports = services["registry"]["ports"]
    assert ports and all(str(p).startswith("127.0.0.1:") for p in ports)


def test_only_the_launcher_has_the_docker_socket(services: dict[str, dict[str, Any]]) -> None:
    holders = {
        name
        for name, service in services.items()
        if any("docker.sock" in str(v) for v in service.get("volumes", []))
    }
    assert holders == {"model-launcher"}
    launcher = services["model-launcher"]
    assert launcher["volumes"] == ["/var/run/docker.sock:/var/run/docker.sock"]  # no run files
    assert launcher["networks"] == ["launcher"]
    assert launcher["user"].startswith("10001:")


def test_the_launcher_is_hardened_and_never_defaults_to_the_root_group(
    services: dict[str, dict[str, Any]],
) -> None:
    launcher = services["model-launcher"]
    assert launcher["read_only"] is True
    assert launcher["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in launcher["security_opt"]
    assert "/tmp" in " ".join(launcher["tmpfs"])
    assert ":${DOCKER_GID:-0}" not in COMPOSE.read_text(encoding="utf-8")  # gid 0 is root's group


def test_workers_share_the_runs_volume_and_the_launcher_network_is_internal(
    services: dict[str, dict[str, Any]],
) -> None:
    for name in ("worker-exp", "worker-inf"):
        assert "peyto-runs:/var/lib/peyto/runs" in services[name]["volumes"]
    loaded = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    assert loaded["networks"]["launcher"]["internal"] is True
    assert "peyto-runs" in loaded["volumes"]


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker not installed")
def test_docker_compose_config_validates_with_the_executor_and_registry_profiles() -> None:
    probe = subprocess.run(["docker", "compose", "version"], capture_output=True, check=False)
    if probe.returncode != 0:
        pytest.skip("docker compose unavailable")
    result = subprocess.run(
        [
            *("docker", "compose", "-f", str(COMPOSE)),
            *("--profile", "executor", "--profile", "registry", "config", "-q"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
