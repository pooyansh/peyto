"""Golden-file tests of the compose renderers, plus one check that Compose accepts the output."""

from __future__ import annotations

import json
import os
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


@pytest.mark.parametrize("example", ["dev", "cloud"])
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
