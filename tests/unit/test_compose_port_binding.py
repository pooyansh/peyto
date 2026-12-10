"""Every published port in compose.yaml and the cloud overlay names a host address."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from peyto.secrets_cli import catalog as ms
from peyto.secrets_cli.stores import FileStore

ROOT = Path(__file__).resolve().parents[2]

LOOPBACK = "127.0.0.1"
pytestmark = pytest.mark.skipif(shutil.which("docker") is None, reason="docker needed")


def _published(files: list[str], extra_env: dict[str, str]) -> list[tuple[str, dict[str, Any]]]:
    cmd = ["docker", "compose"]
    for name in files:
        cmd += ["-f", name]
    cmd += ["--profile", "prefect", "--profile", "lineage-ui", "--profile", "serve"]
    cmd += ["config", "--format", "json"]
    env = {k: v for k, v in os.environ.items() if k != "PEYTO_BIND_ADDR"}
    done = subprocess.run(
        cmd, cwd=ROOT, env={**env, **extra_env}, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    services = json.loads(done.stdout)["services"]
    return [(n, p) for n, s in services.items() for p in s.get("ports") or []]


def test_base_file_publishes_every_port_on_loopback_only() -> None:
    ports = _published(["compose.yaml"], {})
    assert {name for name, _ in ports} >= {"api", "serve", "console", "mlflow", "marquez"}
    for name, port in ports:
        assert port.get("host_ip") == LOOPBACK, f"{name}: {port}"


def test_overlay_publishes_only_caddy_on_loopback_by_default(tmp_path: Path) -> None:
    secrets = tmp_path / "secrets"
    ms.ensure_local_secrets(FileStore(secrets))
    env = {"PEYTO_SECRETS_HOST_DIR": str(secrets)}
    ports = _published(["compose.yaml", "compose.cloud.yaml"], env)
    assert {name for name, _ in ports} == {"caddy"}
    assert all(port.get("host_ip") == LOOPBACK for _, port in ports)


def test_overlay_bind_address_is_a_deliberate_setting(tmp_path: Path) -> None:
    secrets = tmp_path / "secrets"
    ms.ensure_local_secrets(FileStore(secrets))
    env = {"PEYTO_SECRETS_HOST_DIR": str(secrets), "PEYTO_BIND_ADDR": "0.0.0.0"}
    ports = _published(["compose.yaml", "compose.cloud.yaml"], env)
    assert ports and all(port.get("host_ip") == "0.0.0.0" for _, port in ports)
