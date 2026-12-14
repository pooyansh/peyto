"""Golden-file tests of the compose renderers, plus one check that Compose accepts the output."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from peyto.deploy.config import DeployConfig, Secrets, load_config
from peyto.deploy.render import render, write_rendered
from peyto.deploy.render.compose import compose_args
from peyto.secrets_cli.catalog import COMPOSE_SECRETS, ensure_local_secrets, env_var_for
from peyto.secrets_cli.stores import FileStore

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "deploy" / "examples"
GoldenCheck = Callable[[str, dict[str, str]], None]  # the check_golden fixture


def _example(name: str) -> DeployConfig:
    return load_config(EXAMPLES / f"{name}.peyto.deploy.yaml")


@pytest.mark.parametrize("example", ["dev", "cloud", "dev-docker", "dev-data-dir"])
def test_rendering_matches_the_golden_files(example: str, check_golden: GoldenCheck) -> None:
    check_golden(example, render(_example(example)))


@pytest.mark.parametrize("example", ["dev", "cloud"])
def test_rendering_is_deterministic(example: str) -> None:
    assert render(_example(example)) == render(_example(example))


def test_scheduler_off_scales_it_to_zero_and_prefect_adds_the_profile() -> None:
    base = _example("cloud")
    off = base.model_copy(
        update={"services": base.services.model_copy(update={"scheduler": "off"})}
    )
    assert "  scheduler:\n    deploy:\n      replicas: 0\n" in render(off)["compose.peyto.yaml"]
    prefect = base.model_copy(
        update={"services": base.services.model_copy(update={"scheduler": "prefect"})}
    )
    files = render(prefect)
    assert "--profile prefect" in files["command.txt"]
    assert "PEYTO_SCHEDULER_MODE=prefect\n" in files["peyto.env"]


def test_the_repo_env_file_comes_first_so_the_rendered_one_wins() -> None:
    """`--env-file` switches off Compose's own `.env` lookup, so a repo `.env` is named first."""
    config = _example("cloud")
    out = "build/deploy/peyto-cloud"
    assert compose_args(config, out)[:4] == ["-p", "peyto-cloud", "--env-file", f"{out}/peyto.env"]
    assert compose_args(config, out, repo_env=True)[:6] == [
        "-p",
        "peyto-cloud",
        "--env-file",
        ".env",
        "--env-file",
        f"{out}/peyto.env",
    ]
    assert render(config, repo_env=True)["command.txt"].startswith(
        "docker compose -p peyto-cloud --env-file .env "
        "--env-file build/deploy/peyto-cloud/peyto.env "
    )


# --- Compose accepts the rendered files (cheap `config` only, no containers) ------------------


def test_compose_accepts_the_rendered_cloud_files(tmp_path: Path, compose_ok: bool) -> None:
    if not compose_ok:
        pytest.skip("docker compose >= 2.24.4 needed")
    secrets_dir = tmp_path / "secrets"
    ensure_local_secrets(FileStore(secrets_dir))
    config = _example("cloud").model_copy(
        update={"secrets": Secrets(store="file", dir=str(secrets_dir))}
    )
    out = tmp_path / "rendered"
    files = render(config, out_rel=str(out))
    write_rendered(files, out)
    args = files["command.txt"].split()[2:-3]  # drop "docker compose" and "up -d --build"
    done = subprocess.run(
        ["docker", "compose", *args, "config", "--format", "json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    rendered = json.loads(done.stdout)
    assert rendered["name"] == "peyto-cloud"
    assert rendered["services"]["api"]["deploy"]["replicas"] == 2
    assert rendered["services"]["serve"]["deploy"]["replicas"] == 2
    caddy_ports = rendered["services"]["caddy"]["ports"]
    assert {(p["host_ip"], p["published"]) for p in caddy_ports} == {("127.0.0.1", "8443")}


# --- The keychain store: every secret comes from the environment ------------------------------


def test_the_keychain_store_swaps_every_secret_source_for_an_environment_variable() -> None:
    files = render(_example("cloud-keychain"))
    overlay = files["compose.peyto.yaml"]
    for name in COMPOSE_SECRETS:
        assert f"  {name}: !override\n    environment: {env_var_for(name)}\n" in overlay
    assert "PEYTO_SECRETS_HOST_DIR" not in files["peyto.env"]
    assert files["command.txt"].startswith(
        "peyto-secrets exec --store keychain --namespace peyto/peyto-cloud --https-port 8443 "
        "-- docker compose "
    )


def test_the_file_store_overlay_declares_no_secrets() -> None:
    assert "secrets:" not in render(_example("cloud"))["compose.peyto.yaml"]


def test_keychain_rendering_matches_the_golden_files(check_golden: GoldenCheck) -> None:
    check_golden("cloud-keychain", render(_example("cloud-keychain")))


def test_the_command_carries_the_deployments_https_port() -> None:
    base = _example("cloud-keychain")
    config = base.model_copy(
        update={"front_door": base.front_door.model_copy(update={"https_port": 18443})}
    )
    assert "--https-port 18443 -- docker compose" in render(config)["command.txt"]


def test_compose_accepts_the_keychain_overlay_without_any_secret_file(
    tmp_path: Path, compose_ok: bool
) -> None:
    if not compose_ok:
        pytest.skip("docker compose >= 2.24.4 needed")
    out = tmp_path / "rendered"
    files = render(_example("cloud-keychain"), out_rel=str(out))
    write_rendered(files, out)
    args = files["command.txt"].split(" -- ", 1)[1].split()[2:-3]
    done = subprocess.run(
        ["docker", "compose", *args, "config", "--format", "json"],
        cwd=ROOT,
        env={**os.environ, "PEYTO_SECRETS_HOST_DIR": str(tmp_path / "none")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    declared = json.loads(done.stdout)["secrets"]
    assert all("file" not in spec and spec["environment"] for spec in declared.values())


def test_workers_get_a_grace_period_that_outlasts_their_drain_window() -> None:
    config = _example("cloud")
    services = config.services.model_copy(
        update={
            "worker_exp": config.services.worker_exp.model_copy(update={"drain_seconds": 600}),
        }
    )
    overlay = yaml.safe_load(
        render(config.model_copy(update={"services": services}))["compose.peyto.yaml"]
    )["services"]
    exp, inf = overlay["worker-exp"], overlay["worker-inf"]
    assert exp["stop_grace_period"] == "615s"
    assert exp["environment"] == {"PEYTO_WORKER_DRAIN_SECONDS": "600"}
    assert inf["stop_grace_period"] == "105s"  # the default drain of 90 s
    assert inf["environment"] == {"PEYTO_WORKER_DRAIN_SECONDS": "90"}
    assert "stop_grace_period" not in overlay["api"]


def test_the_monitor_learns_the_drain_windows_to_judge_job_durations() -> None:
    config = _example("cloud")
    overlay = yaml.safe_load(render(config)["compose.peyto.yaml"])["services"]
    assert overlay["monitor"]["environment"] == {
        "PEYTO_DRAIN_SECONDS_EXPERIMENT": "90",
        "PEYTO_DRAIN_SECONDS_INFERENCE": "90",
    }  # no platform maximum on compose


def _docker_cloud() -> DeployConfig:
    base = _example("cloud")
    models = base.models.model_copy(
        update={"executor": "docker", "allowed_repositories": ("registry.internal:5000/models",)}
    )
    return base.model_copy(update={"models": models})


def test_docker_models_adds_executor_profile_and_env() -> None:
    files = render(_example("dev-docker"))
    assert "--profile executor" in files["command.txt"]
    services = yaml.safe_load(files["compose.peyto.yaml"])["services"]
    worker = services["worker-exp"]["environment"]
    assert worker["PEYTO_EXECUTOR"] == "launcher"
    assert worker["PEYTO_LAUNCHER_URL"] == "http://model-launcher:8090"
    assert worker["PEYTO_RUNS_DIR"] == "/var/lib/peyto/runs"
    assert worker["PEYTO_DEPLOYMENT"] == "peyto"
    assert json.loads(worker["PEYTO_EXECUTOR_PROFILES"])["default"]["memory_mib"] == 2048
    assert worker["PEYTO_RUN_GRACE_SECONDS"] == "3600"
    assert worker["PEYTO_RUN_DIR_RETENTION_HOURS"] == "24"
    assert worker["PEYTO_WORKER_DRAIN_SECONDS"] == "90"  # the existing keys survive
    launcher = services["model-launcher"]["environment"]
    assert launcher["PEYTO_LAUNCHER_ALLOWED_REPOS"] == "localhost:5050/peyto/models"
    assert launcher["PEYTO_RUNS_VOLUME"] == "peyto_peyto-runs"
    assert launcher["PEYTO_LAUNCHER_INSECURE_DEV"] == "1"
    assert launcher["PEYTO_LAUNCHER_INSECURE_NETWORK"] == "internal"
    assert services["api"]["environment"]["PEYTO_EXECUTOR_BACKEND"] == "docker"
    monitor = services["monitor"]["environment"]  # it places the retrains it submits
    assert monitor["PEYTO_EXECUTOR_BACKEND"] == "docker"
    assert json.loads(monitor["PEYTO_EXECUTOR_PROFILES"])["default"]["memory_mib"] == 2048
    assert "PEYTO_WORKER_DRAIN_SECONDS" not in monitor
    assert "launcher" in services["worker-exp"]["networks"]
    assert "default" in services["worker-exp"]["networks"]  # naming networks drops the default


def test_inprocess_renders_unchanged() -> None:
    for example in ("dev", "cloud"):
        files = render(_example(example))
        assert "launcher" not in files["compose.peyto.yaml"]
        assert "executor" not in files["command.txt"]
        assert "PEYTO_EXECUTOR" not in files["compose.peyto.yaml"]


def test_launcher_token_only_on_cloud() -> None:
    dev = render(_example("dev-docker"))["compose.peyto.yaml"]
    assert "launcher_token" not in dev and "PEYTO_LAUNCHER_TOKEN" not in dev
    cloud = yaml.safe_load(render(_docker_cloud())["compose.peyto.yaml"])["services"]
    for name in ("model-launcher", "worker-exp", "worker-inf"):
        assert cloud[name]["secrets"] == ["launcher_token"]
        assert cloud[name]["environment"]["PEYTO_LAUNCHER_TOKEN_FILE"] == (
            "/run/secrets/launcher_token"
        )
    assert "PEYTO_LAUNCHER_INSECURE_DEV" not in cloud["model-launcher"]["environment"]
    assert "data" in cloud["worker-exp"]["networks"]


def test_runs_dir_owned_by_peyto_in_dockerfile() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "/var/lib/peyto/runs" in dockerfile
    assert "chown peyto /var/lib/peyto/work /var/lib/peyto/scheduler /var/lib/peyto/runs" in (
        dockerfile
    )


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker not installed")
@pytest.mark.parametrize("which", ["dev-docker", "cloud-docker"])
def test_compose_accepts_the_docker_models_output(
    which: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if subprocess.run(["docker", "compose", "version"], capture_output=True).returncode != 0:
        pytest.skip("docker compose unavailable")
    config = _docker_cloud() if which == "cloud-docker" else _example("dev-docker")
    out = tmp_path / "out"
    write_rendered(render(config, str(out)), out)
    if which == "cloud-docker":
        secrets = tmp_path / "secrets"
        ensure_local_secrets(FileStore(secrets), https_port=8443, materialize=True)
        monkeypatch.setenv("PEYTO_SECRETS_HOST_DIR", str(secrets))
    args = compose_args(config, str(out))
    result = subprocess.run(
        ["docker", "compose", *args, "config", "-q"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_the_launcher_token_is_a_keychain_secret_only_with_docker_models() -> None:
    plain = render(_example("cloud-keychain"))["compose.peyto.yaml"]
    assert "launcher_token" not in plain
    base = _example("cloud-keychain")
    docker = base.model_copy(
        update={
            "models": base.models.model_copy(
                update={"executor": "docker", "allowed_repositories": ("reg.internal:5000/m",)}
            )
        }
    )
    overlay = render(docker)["compose.peyto.yaml"]
    assert "  launcher_token: !override\n    environment: PEYTO_SECRET_LAUNCHER_TOKEN\n" in overlay
