"""Fixtures shared by the deployment tests, so test files never import each other."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from peyto.deploy.config import Secrets, load_config
from peyto.deploy.render import render, write_rendered
from peyto.secrets_cli.catalog import ensure_local_secrets
from peyto.secrets_cli.stores import FileStore

ROOT = Path(__file__).resolve().parents[3]
GOLDEN = Path(__file__).parent / "golden"
MIN_COMPOSE = (2, 24, 4)


@pytest.fixture
def check_golden() -> Callable[[str, dict[str, str]], None]:
    """Compare rendered files with ``golden/<example>/``; PEYTO_UPDATE_GOLDEN=1 rewrites them."""

    def check(example: str, files: dict[str, str]) -> None:
        folder = GOLDEN / example
        if os.environ.get("PEYTO_UPDATE_GOLDEN") == "1":
            folder.mkdir(parents=True, exist_ok=True)
            for name, text in files.items():
                (folder / name).write_text(text)
        assert sorted(files) == sorted(p.name for p in folder.iterdir())
        for name, text in files.items():
            assert text == (folder / name).read_text(), (
                f"{example}/{name} differs from the golden file"
            )

    return check


def _compose_ok() -> bool:
    if shutil.which("docker") is None:
        return False
    done = subprocess.run(
        ["docker", "compose", "version", "--short"], capture_output=True, text=True, check=False
    )
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", done.stdout)
    return bool(match) and tuple(map(int, match.groups())) >= MIN_COMPOSE


@pytest.fixture(scope="session")
def compose_ok() -> bool:
    """Docker Compose 2.24.4 or newer is installed (``config`` only, no daemon needed)."""
    return _compose_ok()


@pytest.fixture(scope="module")
def compose_cloud_services(
    compose_ok: bool, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """``docker compose config`` services of the cloud example (skips without Compose)."""
    if not compose_ok:
        pytest.skip("docker compose >= 2.24.4 needed")
    folder = tmp_path_factory.mktemp("cloud")
    ensure_local_secrets(FileStore(folder / "secrets"))
    config = load_config(ROOT / "deploy" / "examples" / "cloud.peyto.deploy.yaml")
    config = config.model_copy(
        update={"secrets": Secrets(store="file", dir=str(folder / "secrets"))}
    )
    out = folder / "rendered"
    files = render(config, out_rel=str(out))
    write_rendered(files, out)
    args = files["command.txt"].split()[2:-3]  # drop "docker compose" and "up -d --build"
    done = subprocess.run(
        ["docker", "compose", *args, "config", "--format", "json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    services: dict[str, Any] = json.loads(done.stdout)["services"]
    return services
