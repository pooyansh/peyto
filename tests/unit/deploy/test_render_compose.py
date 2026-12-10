"""Golden-file tests of the compose renderers, plus one check that Compose accepts the output."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from peyto.deploy.config import DeployConfig, Secrets, load_config
from peyto.deploy.render import RenderError, render, write_rendered
from peyto.deploy.render.compose import compose_args

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "deploy" / "examples"
GOLDEN = Path(__file__).parent / "golden"
UPDATE = os.environ.get("PEYTO_UPDATE_GOLDEN") == "1"


def _example(name: str) -> DeployConfig:
    return load_config(EXAMPLES / f"{name}.peyto.deploy.yaml")


def check_golden(example: str, files: dict[str, str]) -> None:
    """Compare ``files`` with golden/<example>/; PEYTO_UPDATE_GOLDEN=1 rewrites them."""
    folder = GOLDEN / example
    if UPDATE:
        folder.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (folder / name).write_text(text)
    assert sorted(files) == sorted(p.name for p in folder.iterdir())
    for name, text in files.items():
        assert text == (folder / name).read_text(), f"{example}/{name} differs from the golden file"


@pytest.mark.parametrize("example", ["dev", "cloud"])
def test_rendering_matches_the_golden_files(example: str) -> None:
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


def test_the_keychain_store_is_refused_until_peyto_secrets_exists() -> None:
    config = _example("cloud").model_copy(update={"secrets": Secrets(store="keychain")})
    with pytest.raises(RenderError, match="keychain store arrives with peyto-secrets"):
        render(config)


def test_a_target_without_a_renderer_is_refused() -> None:
    with pytest.raises(RenderError, match="no renderer for target 'aws'"):
        render(_example("aws"))


# --- Compose accepts the rendered files (cheap `config` only, no containers) ------------------


def _compose_ok() -> bool:
    if shutil.which("docker") is None:
        return False
    out = subprocess.run(
        ["docker", "compose", "version", "--short"], capture_output=True, text=True, check=False
    ).stdout
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", out)
    return bool(match) and tuple(map(int, match.groups())) >= (2, 24, 4)


@pytest.mark.skipif(not _compose_ok(), reason="docker compose >= 2.24.4 needed")
def test_compose_accepts_the_rendered_cloud_files(tmp_path: Path) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_secrets as ms  # Chunk 2 (Task 9) switches this to peyto.secrets_cli

    secrets_dir = tmp_path / "secrets"
    ms.make_secrets(secrets_dir)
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
