"""Checks of the cloud overlay (compose.cloud.yaml) as rendered by `docker compose config`."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from peyto.secrets_cli import catalog as ms
from peyto.secrets_cli.stores import FileStore

ROOT = Path(__file__).resolve().parents[2]

MIN_COMPOSE = (2, 24, 4)  # `!reset` / `!override`
DATABASES = ("postgres", "feast-db", "marquez-db")
PEYTO_DSN_SERVICES = {
    "api": "PEYTO_API_DSN_FILE",
    "worker-exp": "PEYTO_APP_DSN_FILE",
    "worker-inf": "PEYTO_APP_DSN_FILE",
    "monitor": "PEYTO_MONITOR_DSN_FILE",
    "serve": "PEYTO_SERVE_DSN_FILE",
    "console": "PEYTO_CONSOLE_DSN_FILE",
    "migrate": "PEYTO_MIGRATE_APP_DSN_FILE",
    "bootstrap-key": "PEYTO_MIGRATE_APP_DSN_FILE",
}
SECRET_NAME_RE = re.compile(r"(DSN|PASSWORD|_PW|SECRET|WEBHOOK|_KEY)(_FILE)?$")
WEBHOOK_URL = "https://hooks.example.test/services/T0000/B0000/abcdefghijklmnopqrstuvwx"
FRONT_DOOR_PORTS = {8443}  # caddy: the apps and MLflow (HTTPS port is the same inside)
REPLICATED = ("api", "serve")
# Who may read which feature-store login, and nobody else.
FEAST_PASSWORDS = {
    "feast-apply": "role_password_feast",
    "worker-exp": "role_password_feast_worker",
    "worker-inf": "role_password_feast_worker",
    "monitor": "role_password_feast_worker",
    "serve": "role_password_feast_serve",
}


def _compose_version() -> tuple[int, ...] | None:
    if shutil.which("docker") is None:
        return None
    probe = subprocess.run(
        ["docker", "compose", "version", "--short"], capture_output=True, text=True, check=False
    )
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", probe.stdout)
    return tuple(int(part) for part in match.groups()) if match else None


_VERSION = _compose_version()
pytestmark = pytest.mark.skipif(
    _VERSION is None or _VERSION < MIN_COMPOSE, reason="docker compose >= 2.24.4 needed"
)


def _render(secrets_dir: Path, *profiles: str) -> tuple[str, dict[str, Any]]:
    cmd = ["docker", "compose", "-f", "compose.yaml", "-f", "compose.cloud.yaml"]
    for profile in profiles:
        cmd += ["--profile", profile]
    cmd += ["config", "--format", "json"]
    env = {**os.environ, "PEYTO_SECRETS_HOST_DIR": str(secrets_dir)}
    done = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    return done.stdout, json.loads(done.stdout)


@pytest.fixture(scope="module")
def secrets_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    target = tmp_path_factory.mktemp("cloud") / "secrets"
    ms.ensure_local_secrets(FileStore(target))
    # The generator keeps an existing alert_webhook, so the test URL survives.
    (target / "alert_webhook").write_text(WEBHOOK_URL)
    return target


@pytest.fixture(scope="module")
def rendered(secrets_dir: Path) -> tuple[str, dict[str, Any]]:
    return _render(secrets_dir, "prefect", "lineage-ui", "tools")


@pytest.fixture(scope="module")
def services(rendered: tuple[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return dict(rendered[1]["services"])


def _secrets(service: dict[str, Any]) -> set[str]:
    return {entry["source"] for entry in service.get("secrets", [])}


def _needs(services: dict[str, dict[str, Any]], name: str) -> set[str]:
    """Every service ``name`` transitively waits for."""
    seen: set[str] = set()
    todo = [name]
    while todo:
        for dep in services[todo.pop()].get("depends_on", {}):
            if dep not in seen:
                seen.add(dep)
                todo.append(dep)
    return seen


def test_no_secret_value_appears_in_the_rendered_config(
    rendered: tuple[str, dict[str, Any]], secrets_dir: Path
) -> None:
    text = rendered[0]
    for path in secrets_dir.iterdir():
        value = path.read_text().strip()
        if len(value) >= ms.SECRET_BYTES:
            assert value not in text, path.name


def test_the_webhook_url_is_a_secret_file_and_absent_from_the_rendered_config(
    rendered: tuple[str, dict[str, Any]], services: dict[str, dict[str, Any]]
) -> None:
    assert WEBHOOK_URL not in rendered[0]
    assert services["monitor"]["environment"]["PEYTO_ALERT_WEBHOOK_FILE"] == (
        "/run/secrets/alert_webhook"
    )
    assert "PEYTO_ALERT_WEBHOOK" not in services["monitor"]["environment"]


def test_tool_services_are_opt_in_one_offs_with_one_login_each(
    services: dict[str, dict[str, Any]],
) -> None:
    load, sdk = services["peyto-load"], services["sdk-client"]
    assert load["profiles"] == sdk["profiles"] == ["tools"]
    assert _secrets(load) == {"dsn_features_loader"}
    assert _secrets(sdk) == {"dsn_features_reader"}
    for service in (load, sdk):
        assert set(service["networks"]) == {"data"}
        assert not service.get("ports")
        assert service["restart"] == "no"
    assert load["entrypoint"] == ["peyto-load"]
    assert sdk["environment"] == {"PEYTO_FEATURES_DSN_FILE": "/run/secrets/dsn_features_reader"}


def test_secret_like_variables_are_only_ever_file_references(
    services: dict[str, dict[str, Any]],
) -> None:
    for name, service in services.items():
        for var, value in service.get("environment", {}).items():
            if SECRET_NAME_RE.search(var):
                assert var.endswith("_FILE"), f"{name}: {var} is a plain value"
                assert str(value).startswith("/run/secrets/"), f"{name}: {var}"


@pytest.mark.parametrize(("name", "var"), sorted(PEYTO_DSN_SERVICES.items()))
def test_every_peyto_service_reads_its_dsn_from_a_mounted_secret(
    services: dict[str, dict[str, Any]], name: str, var: str
) -> None:
    path = services[name]["environment"][var]
    assert path.startswith("/run/secrets/dsn_")
    assert path.rsplit("/", 1)[1] in _secrets(services[name])


def test_each_service_mounts_only_its_own_secrets(services: dict[str, dict[str, Any]]) -> None:
    assert _secrets(services["api"]) == {"dsn_api"}
    assert _secrets(services["console"]) == {"dsn_console", "console_proxy_secret"}
    assert _secrets(services["scheduler"]) == {"scheduler_api_key"}
    assert _secrets(services["worker-exp"]) == {"dsn_exp", "role_password_feast_worker"}
    assert _secrets(services["worker-inf"]) == {"dsn_inf", "role_password_feast_worker"}
    assert _secrets(services["serve"]) == {"dsn_serve", "role_password_feast_serve"}
    assert _secrets(services["mlflow"]) == {"dsn_mlflow_backend", "minio_aws_credentials"}
    assert _secrets(services["minio"]) == {"minio_root_user", "minio_root_password"}
    assert _secrets(services["minio-init"]) == {
        "minio_root_user",
        "minio_root_password",
        "minio_mlflow_user",
        "minio_mlflow_password",
    }
    assert _secrets(services["marquez"]) == {"role_password_marquez_role"}
    assert _secrets(services["bootstrap-key"]) == {
        "dsn_migrate_app",
        "bootstrap_admin_key",
        "scheduler_api_key",
    }
    for name, secret in FEAST_PASSWORDS.items():
        assert secret in _secrets(services[name])
    holders = {
        n for n, s in services.items() if any("role_password_feast" in x for x in _secrets(s))
    }
    assert "api" not in holders and "console" not in holders


def test_only_the_migrate_service_holds_the_superuser_dsns_and_role_passwords(
    services: dict[str, dict[str, Any]],
) -> None:
    for name, service in services.items():
        mounted = _secrets(service)
        if name not in {"migrate", "bootstrap-key"}:
            assert not mounted & {"dsn_migrate_app", "dsn_migrate_features"}, name
            assert "postgres_password" not in mounted or name == "postgres"


def test_migrate_sets_every_role_password_without_shell_expansion(
    services: dict[str, dict[str, Any]],
) -> None:
    migrate = services["migrate"]
    command = " ".join(migrate["command"])
    assert "$" not in command and "--dsn" not in command
    assert command.count("--set-passwords") == 2
    roles = (*ms.APP_ROLES, *ms.FEATURE_ROLES)
    env = migrate["environment"]
    for role in roles:
        assert re.search(rf"\b{role}\b", command), role
        assert env[f"PEYTO_ROLE_PASSWORD_{role.upper()}_FILE"] == (
            f"/run/secrets/role_password_{role}"
        )
    assert env["PEYTO_MIGRATE_FEATURES_DSN_FILE"] == "/run/secrets/dsn_migrate_features"


def test_everything_that_logs_in_waits_for_the_passwords(
    services: dict[str, dict[str, Any]],
) -> None:
    for name in ("api", "console", "mlflow", "bootstrap-key", "feast-apply", "serve"):
        assert "migrate" in _needs(services, name), name
    for name in ("worker-exp", "worker-inf", "monitor"):
        assert "migrate" in _needs(services, name), name
    assert "bootstrap-key" in _needs(services, "scheduler")


def test_databases_publish_nothing_and_sit_on_the_data_network_only(
    services: dict[str, dict[str, Any]],
) -> None:
    for name in DATABASES:
        assert not services[name].get("ports"), name
        assert set(services[name]["networks"]) == {"data"}, name


def test_only_caddy_publishes_host_ports(services: dict[str, dict[str, Any]]) -> None:
    published = {
        name: {int(p["target"]) for p in service["ports"]}
        for name, service in services.items()
        if service.get("ports")
    }
    assert published == {"caddy": FRONT_DOOR_PORTS}
    assert set(services["caddy"]["networks"]) == {"edge", "app"}
    on_edge = {n for n, s in services.items() if "edge" in s["networks"]}
    assert on_edge == {"caddy"}  # internal networks cannot publish ports; edge is caddy's alone


@pytest.mark.parametrize("name", REPLICATED)
def test_api_and_serve_run_two_replicas_that_can_coexist(
    services: dict[str, dict[str, Any]], name: str
) -> None:
    service = services[name]
    assert service["deploy"]["replicas"] == 2
    assert "container_name" not in service
    assert not service.get("ports")


def test_one_shot_jobs_and_singletons_are_not_replicated(
    services: dict[str, dict[str, Any]],
) -> None:
    for name, service in services.items():
        if name not in REPLICATED:
            assert service.get("deploy", {}).get("replicas", 1) == 1, name


def test_caddy_is_reachable_as_peyto_localhost_on_the_app_network(
    services: dict[str, dict[str, Any]],
) -> None:
    caddy = services["caddy"]
    assert caddy["networks"]["app"]["aliases"] == ["peyto.localhost"]
    assert re.fullmatch(r"caddy:2\.\d+\.\d+-alpine", caddy["image"])
    mounts = {v["target"]: v for v in caddy["volumes"]}
    assert mounts["/etc/caddy/Caddyfile"]["read_only"] is True


def test_caddyfile_balances_replicas_and_ejects_only_on_connection_failures() -> None:
    text = (ROOT / "deploy/caddy/Caddyfile").read_text()
    assert "dynamic a {args[0]} {args[1]}" in text
    assert "lb_policy round_robin" in text
    assert "unhealthy_status" not in text  # a business 5xx must not eject a replica
    assert "health_uri" not in text  # active probes do not apply to dynamic upstreams
    for line in (
        "fail_duration 30s",
        "max_fails 1",
        "lb_retries 2",
        "lb_try_duration 5s",
    ):
        assert line in text
    assert "import replicas api 8000" in text and "import replicas serve 8001" in text
    assert text.index("/v1/online/*") < text.index("handle /v1/*")  # the specific route first
    assert "TODO" not in text


def test_app_and_data_networks_are_internal_and_edge_is_not(
    rendered: tuple[str, dict[str, Any]],
) -> None:
    networks = rendered[1]["networks"]
    assert networks["app"]["internal"] is True
    assert networks["data"]["internal"] is True
    assert not networks["edge"].get("internal")


def test_only_services_that_need_a_database_join_the_data_network(
    services: dict[str, dict[str, Any]],
) -> None:
    on_data = {n for n, s in services.items() if "data" in s["networks"]}
    assert on_data == {
        *DATABASES, "migrate", "bootstrap-key", "feast-apply", "mlflow", "marquez", "api",
        "worker-exp", "worker-inf", "monitor", "serve", "console", "minio", "minio-init",
        "peyto-load", "sdk-client",
    }  # fmt: skip
    for name in ("scheduler", "marquez-web", "prefect-scheduler", "prefect-server"):
        assert set(services[name]["networks"]) == {"app"}, name


def test_databases_have_no_trust_auth_and_use_scram_with_tls(
    services: dict[str, dict[str, Any]],
) -> None:
    for name in DATABASES:
        env = services[name]["environment"]
        assert "POSTGRES_HOST_AUTH_METHOD" not in env
        assert env["POSTGRES_INITDB_ARGS"] == "--auth-host=scram-sha-256"
        assert env["POSTGRES_PASSWORD_FILE"].startswith("/run/secrets/")
        assert {f"{name}.key", f"{name}.crt", "ca.crt"} <= _secrets(services[name])
        assert "ca.key" not in _secrets(services[name])
        assert services[name]["entrypoint"][0] == "sh"


def test_pg_hba_has_no_plain_tcp_and_no_trust_line() -> None:
    lines = [
        line.split()
        for line in (ROOT / "deploy/postgres/pg_hba.conf").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert ["hostssl", "all", "all", "all", "scram-sha-256"] in lines
    assert all(line[0] in {"local", "hostssl"} for line in lines)
    assert all(line[-1] != "trust" for line in lines)


def test_postgres_shim_hands_the_key_to_the_postgres_user_before_starting() -> None:
    script = ROOT / "deploy/postgres/entrypoint.sh"
    text = script.read_text()
    assert "-o postgres" in text and "-m 0600" in text
    for flag in ("ssl=on", "ssl_cert_file", "ssl_key_file", "ssl_ca_file", "hba_file"):
        assert flag in text
    assert text.index("install -m 0600") < text.index("exec docker-entrypoint.sh")
    assert subprocess.run(["sh", "-n", str(script)], check=False).returncode == 0


def test_marquez_logs_in_as_its_own_role_over_tls(services: dict[str, dict[str, Any]]) -> None:
    env = services["marquez"]["environment"]
    assert env["POSTGRES_USER"] == "marquez_role"
    assert "POSTGRES_PASSWORD" not in env
    assert env["POSTGRES_URL_PARAMS"] == "?sslmode=require"


def test_feast_clients_use_tls_and_the_monitor_holds_no_serve_login(
    services: dict[str, dict[str, Any]],
) -> None:
    for name in FEAST_PASSWORDS:
        env = services[name]["environment"]
        assert env["FEAST_PG_SSLMODE"] == "require"
        assert env["FEAST_PG_PW_FILE"] == f"/run/secrets/{FEAST_PASSWORDS[name]}"
    assert services["monitor"]["environment"]["PEYTO_MONITOR_ONLINE_USER"] == "feast_worker"


def test_scheduler_uses_its_service_key_not_the_admin_key(
    services: dict[str, dict[str, Any]],
) -> None:
    env = services["scheduler"]["environment"]
    assert env["PEYTO_SCHEDULER_KEY_FILE"] == "/run/secrets/scheduler_api_key"
    assert "PEYTO_SCHEDULER_KEY" not in env
    assert "bootstrap_admin_key" not in _secrets(services["scheduler"])
    assert "--roles service" in " ".join(services["bootstrap-key"]["command"])


def test_serve_is_always_on_and_discovers_specs_by_default(
    services: dict[str, dict[str, Any]],
) -> None:
    assert not services["serve"].get("profiles")
    assert services["serve"]["environment"]["PEYTO_SERVE_SPECS"] == "*"


def test_every_declared_secret_file_exists_in_the_generated_directory(
    rendered: tuple[str, dict[str, Any]], secrets_dir: Path
) -> None:
    for name, spec in rendered[1]["secrets"].items():
        assert Path(spec["file"]) == secrets_dir / name


def test_the_overlay_renders_without_the_prefect_profile_too(secrets_dir: Path) -> None:
    _, plain = _render(secrets_dir)
    assert "prefect-scheduler" not in plain["services"]


def test_caddy_serves_a_certificate_from_the_local_ca_and_knows_its_public_port(
    services: dict[str, dict[str, Any]],
) -> None:
    caddy = services["caddy"]
    assert {"caddy.crt", "caddy.key"} <= _secrets(caddy)
    assert "ca.key" not in _secrets(caddy)
    assert caddy["environment"]["PEYTO_HTTPS_PORT"] == "8443"
    ports = {(p["published"], p["target"]) for p in caddy["ports"]}
    assert ports == {("8443", 8443)}  # same number inside: dex's issuer URL


def test_dex_and_oauth2_proxy_are_pinned_and_only_on_the_app_network(
    services: dict[str, dict[str, Any]],
) -> None:
    for name in ("dex", "oauth2-proxy"):
        service = services[name]
        assert set(service["networks"]) == {"app"}, name
        assert not service.get("ports"), name
        assert re.search(r":v\d+\.\d+\.\d+$", service["image"]), service["image"]
    assert _secrets(services["dex"]) == {"dex_config"}
    assert _secrets(services["oauth2-proxy"]) == {
        "ca.crt",
        "dex_client_secret",
        "oauth2_proxy_cookie_secret",
    }


def test_oauth2_proxy_reads_its_secrets_from_files_and_trusts_the_proxy_chain(
    services: dict[str, dict[str, Any]],
) -> None:
    proxy = services["oauth2-proxy"]
    flags = " ".join(proxy["command"])
    for wanted in (
        "--client-secret-file=/run/secrets/dex_client_secret",
        "--cookie-secret-file=/run/secrets/oauth2_proxy_cookie_secret",
        "--provider-ca-file=/run/secrets/ca.crt",
        "--oidc-issuer-url=https://peyto.localhost:8443/dex",
        "--cookie-secure=true",
        "--reverse-proxy=true",
        "--set-xauthrequest=true",
    ):
        assert wanted in flags, wanted
    assert "--client-secret=" not in flags and "--cookie-secret=" not in flags
    assert not proxy.get("environment")


def test_the_console_trusts_proxy_headers_and_nothing_else_does(
    services: dict[str, dict[str, Any]],
) -> None:
    assert services["console"]["environment"]["PEYTO_CONSOLE_AUTH"] == "proxy"
    env = services["console"]["environment"]
    assert env["PEYTO_CONSOLE_PROXY_TOKEN_FILE"] == "/run/secrets/console_proxy_secret"
    # only the console and Caddy (which adds it toward the console) hold the shared secret
    holders = {n for n, s in services.items() if "console_proxy_secret" in _secrets(s)}
    assert holders == {"console", "caddy"}
    for name, service in services.items():
        if name != "console":
            assert "PEYTO_CONSOLE_AUTH" not in service.get("environment", {}), name


def test_caddyfile_gates_only_the_console_and_mlflow_and_strips_forged_identity_headers() -> None:
    text = (ROOT / "deploy/caddy/Caddyfile").read_text()
    for header in ("User", "Email", "Groups"):
        assert f"request_header -X-Auth-Request-{header}" in text
    assert text.index("request_header -X-Auth-Request-User") < text.index(
        "forward_auth oauth2-proxy"
    )
    assert "copy_headers X-Auth-Request-User X-Auth-Request-Email X-Auth-Request-Groups" in text
    assert "handle /oauth2/*" in text and "handle /dex/*" in text
    # the trailing `?` drops the client's query string, so a client `rd` cannot set the return URL
    assert "rewrite * /oauth2/start?\n" in text and "status 401" in text
    assert (
        "X-Auth-Request-Redirect {scheme}://{http.request.hostport}{http.request.orig_uri}" in text
    )
    assert "?rd=" not in text  # the return URL is never built by hand (it would need escaping)
    assert text.count("import sso") == 2  # the console's catch-all handle and the /mlflow handle
    mlflow_part = text[text.index("handle /mlflow/*") :]
    mlflow_part = mlflow_part[: mlflow_part.index("# Everything else")]
    assert "header_regexp X-Auth-Request-Groups" in mlflow_part  # admin group only
    assert "peyto-admin" in mlflow_part and "403" in mlflow_part
    assert mlflow_part.index("import sso") < mlflow_part.index("respond @not_mlflow_admin")
    assert mlflow_part.index("respond @not_mlflow_admin") < mlflow_part.index("reverse_proxy")
    api_part = text[text.index("handle /v1/online/*") : text.index("# MLflow runs")]
    assert "sso" not in api_part  # api and serve keep their X-API-Key authentication


def test_caddyfile_does_not_route_the_interactive_api_docs() -> None:
    text = (ROOT / "deploy/caddy/Caddyfile").read_text()
    routes = "\n".join(line for line in text.splitlines() if not line.strip().startswith("#"))
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert path not in routes, path
    assert "@api path /healthz\n" in text


def test_caddy_adds_the_proxy_secret_to_the_console_and_strips_the_clients_own() -> None:
    text = (ROOT / "deploy/caddy/Caddyfile").read_text()
    assert "request_header -X-Peyto-Proxy-Secret" in text  # a client value is never forwarded
    console = text[text.index("# Everything else is the console") :]
    assert "header_up X-Peyto-Proxy-Secret {file./run/secrets/console_proxy_secret}" in console
    assert text.count("X-Peyto-Proxy-Secret {file.") == 1  # added toward no other upstream


PINNED_RE = re.compile(r":RELEASE\.\d{4}-\d{2}-\d{2}T[\d-]+Z@sha256:[0-9a-f]{64}$")


def _command_text(service: dict[str, Any]) -> str:
    return " ".join(service.get("command") or [])


def test_minio_is_pinned_private_and_reads_its_login_from_secret_files(
    services: dict[str, dict[str, Any]],
) -> None:
    minio = services["minio"]
    assert PINNED_RE.search(minio["image"])
    assert not minio.get("ports")
    assert set(minio["networks"]) == {"data"}
    assert minio["healthcheck"]["test"][0] == "CMD"
    assert minio["environment"] == {
        "MINIO_ROOT_USER_FILE": "/run/secrets/minio_root_user",
        "MINIO_ROOT_PASSWORD_FILE": "/run/secrets/minio_root_password",
    }
    init = services["minio-init"]
    assert PINNED_RE.search(init["image"])
    assert init["restart"] == "no"
    assert set(init["networks"]) == {"data"}
    script = " ".join(init["entrypoint"])
    assert "mb --ignore-existing local/mlflow" in script
    assert "admin policy create local mlflow-bucket" in script and "policy attach" in script
    assert init["depends_on"]["minio"]["condition"] == "service_healthy"


def test_mlflow_stores_artifacts_in_minio_and_exposes_no_secret_in_args_or_env(
    services: dict[str, dict[str, Any]],
) -> None:
    mlflow = services["mlflow"]
    command = _command_text(mlflow)
    assert "--artifacts-destination s3://mlflow" in command and "--serve-artifacts" in command
    assert "--backend-store-uri" not in command and "MLFLOW_BACKEND_DSN" not in command
    assert 'MLFLOW_BACKEND_STORE_URI="$$(cat /run/secrets/dsn_mlflow_backend)"' in command
    assert "export MLFLOW_BACKEND_STORE_URI" in command and "exec mlflow server" in command
    assert mlflow["environment"] == {
        "MLFLOW_S3_ENDPOINT_URL": "http://minio:9000",
        "AWS_SHARED_CREDENTIALS_FILE": "/run/secrets/minio_aws_credentials",
    }
    assert mlflow["depends_on"]["minio-init"]["condition"] == "service_completed_successfully"
    assert not mlflow.get("volumes")


def test_only_mlflow_and_minio_hold_storage_credentials(
    services: dict[str, dict[str, Any]],
) -> None:
    held = {
        "minio_root_user",
        "minio_root_password",
        "minio_mlflow_user",
        "minio_mlflow_password",
        "minio_aws_credentials",
    }
    holders = {name for name, service in services.items() if _secrets(service) & held}
    assert holders == {"minio", "minio-init", "mlflow"}
    root = {"minio_root_user", "minio_root_password"}
    assert _secrets(services["mlflow"]).isdisjoint(root)  # MLflow never holds the root login
    for name, service in services.items():
        env = service.get("environment", {})
        if name not in ("mlflow", "minio"):
            assert not any(k.startswith(("AWS_", "MINIO_", "MLFLOW_S3")) for k in env), name


def test_mlflow_runs_under_the_prefix_and_every_client_uses_it(
    services: dict[str, dict[str, Any]],
) -> None:
    assert "--static-prefix /mlflow" in _command_text(services["mlflow"])
    assert '--cors-allowed-origins "https://peyto.localhost:8443"' in _command_text(
        services["mlflow"]
    )  # the browser's Origin on the UI's POSTs
    assert (
        '"mlflow:5000,mlflow,localhost:5000,127.0.0.1:5000,peyto.localhost:8443,peyto.localhost"'
        in _command_text(services["mlflow"])
    )  # Caddy passes the public Host on
    assert "/mlflow/health" in " ".join(services["mlflow"]["healthcheck"]["test"])
    clients = [n for n, s in services.items() if "MLFLOW_TRACKING_URI" in s.get("environment", {})]
    assert set(clients) == {"api", "worker-exp", "worker-inf", "monitor", "serve"}
    for name in clients:
        assert services[name]["environment"]["MLFLOW_TRACKING_URI"] == "http://mlflow:5000/mlflow"
    text = (ROOT / "deploy/caddy/Caddyfile").read_text()
    assert "handle /mlflow/*" in text and "peyto.localhost:5000" not in text


def test_marquez_startup_stops_when_its_secret_cannot_be_read(
    services: dict[str, dict[str, Any]],
) -> None:
    script = " ".join(services["marquez"]["entrypoint"])
    assert ";" not in script  # every step is chained with &&, so a failed read stops the start
    assert script.index("cat /run/secrets/role_password_marquez_role") < script.index("exec ")


def test_polling_healthchecks_probe_fast_while_starting(
    services: dict[str, dict[str, Any]],
) -> None:
    for name, service in services.items():
        check = service.get("healthcheck", {})
        if "interval" in check:
            assert "start_period" in check and "start_interval" in check, name


def test_a_keychain_rendered_deployment_keeps_the_postgres_key_shim(tmp_path: Path) -> None:
    """The shim copies /run/secrets/<db>.key whatever its source, so no host file is needed."""
    from peyto.deploy.config import load_config
    from peyto.deploy.render import render, write_rendered

    out = tmp_path / "rendered"
    config = load_config(ROOT / "deploy" / "examples" / "cloud-keychain.peyto.deploy.yaml")
    files = render(config, out_rel=str(out))
    write_rendered(files, out)
    args = files["command.txt"].split(" -- ", 1)[1].split()[2:-3]
    env = {**os.environ, "PEYTO_SECRETS_HOST_DIR": str(tmp_path / "nowhere")}
    done = subprocess.run(
        ["docker", "compose", *args, "config", "--format", "json"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    services = json.loads(done.stdout)["services"]
    for name in DATABASES:
        assert services[name]["entrypoint"] == ["sh", "/usr/local/bin/peyto-pg-entrypoint.sh"]
        assert f"{name}.key" in _secrets(services[name])
