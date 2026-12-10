"""peyto-deploy render | check | compose."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from peyto.deploy import cli

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "deploy" / "examples"


@pytest.fixture
def cloud_cfg(tmp_path: Path) -> Path:
    path = tmp_path / "peyto.deploy.yaml"
    shutil.copy(EXAMPLES / "cloud.peyto.deploy.yaml", path)
    return path


def test_render_writes_the_files_and_prints_the_command(
    cloud_cfg: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert cli.main(["-c", str(cloud_cfg), "--root", str(ROOT), "render", "--out", str(out)]) == 0
    assert (out / "compose.peyto.yaml").is_file()
    printed = capsys.readouterr().out
    assert "docker compose -p peyto-cloud" in printed
    assert f"--env-file {out}/peyto.env" in printed


def test_a_bad_file_exits_2_and_names_the_field(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "version: 1\nname: x1\ntarget: compose\nsecrets: {store: vault}\nsso: {provider: none}\n"
    )
    assert cli.main(["-c", str(bad), "render"]) == 2
    assert "secrets.store" in capsys.readouterr().err


def test_check_passes_after_render_and_fails_when_a_file_goes_stale(
    cloud_cfg: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    from peyto.deploy.check import compose_secret_names

    for name in compose_secret_names(ROOT):
        (secrets_dir / name).write_text("x")
    cloud_cfg.write_text(cloud_cfg.read_text().replace("dir: secrets", f"dir: {secrets_dir}"))
    base = ["-c", str(cloud_cfg), "--root", str(ROOT)]
    assert cli.main([*base, "render", "--out", str(out)]) == 0
    assert cli.main([*base, "check", "--out", str(out)]) == 0
    (out / "peyto.env").write_text("tampered\n")
    assert cli.main([*base, "check", "--out", str(out)]) == 1
    assert "stale: peyto.env" in capsys.readouterr().out


def test_check_names_missing_secret_files_without_reading_values(
    cloud_cfg: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    cloud_cfg.write_text(cloud_cfg.read_text().replace("dir: secrets", f"dir: {tmp_path}/none"))
    base = ["-c", str(cloud_cfg), "--root", str(ROOT)]
    cli.main([*base, "render", "--out", str(out)])
    assert cli.main([*base, "check", "--out", str(out)]) == 1
    assert "missing secret: dsn_api" in capsys.readouterr().out


def test_compose_runs_docker_compose_with_the_rendered_files(
    cloud_cfg: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    class Done:
        returncode = 0

    def fake_run(cmd: list[str], **kwargs: Any) -> Done:
        calls.append({"cmd": cmd, **kwargs})
        return Done()

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    out = tmp_path / "out"
    base = ["-c", str(cloud_cfg), "--root", str(ROOT)]
    assert cli.main([*base, "render", "--out", str(out)]) == 0
    assert cli.main([*base, "compose", "--out", str(out), "--", "ps"]) == 0
    cmd = calls[0]["cmd"]
    assert cmd[:4] == ["docker", "compose", "-p", "peyto-cloud"]
    assert cmd[-1] == "ps"
    assert calls[0]["cwd"] == ROOT


def test_compose_refuses_to_run_on_stale_files(
    cloud_cfg: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    args = ["-c", str(cloud_cfg), "--root", str(ROOT), "compose", "--out", str(out), "--", "ps"]
    assert cli.main(args) == 1
    assert "run `peyto-deploy render` first" in capsys.readouterr().err


@pytest.mark.parametrize("has_env", [False, True])
def test_render_names_the_repo_env_file_only_when_it_exists(
    cloud_cfg: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], has_env: bool
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    if has_env:
        (root / ".env").write_text("PEYTO_EXAMPLE=1\n")
    assert cli.main(["-c", str(cloud_cfg), "--root", str(root), "render"]) == 0
    printed = capsys.readouterr().out
    first = "--env-file .env --env-file build/deploy/peyto-cloud/peyto.env"
    assert (first in printed) is has_env
    assert "--env-file build/deploy/peyto-cloud/peyto.env" in printed


def test_importing_the_cli_does_not_import_httpx() -> None:
    code = "import sys, peyto.deploy.cli; print('httpx' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "False"
