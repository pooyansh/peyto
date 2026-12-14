"""peyto-deploy render | check | compose."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from peyto.deploy import cli
from peyto.deploy.check import Probe, ProbeResult
from peyto.secrets_cli.catalog import ensure_local_secrets
from peyto.secrets_cli.stores import KeychainStore

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "deploy" / "examples"


class _Done:
    def __init__(self, stdout: str = "", returncode: int = 0) -> None:
        self.stdout = stdout
        self.returncode = returncode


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


def test_render_aws_prints_the_tofu_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    config = EXAMPLES / "aws.peyto.deploy.yaml"
    assert cli.main(["-c", str(config), "--root", str(ROOT), "render", "--out", str(out)]) == 0
    assert (out / "terraform.tfvars.json").is_file()
    printed = capsys.readouterr().out
    assert f"tofu -chdir=deploy/aws plan -var-file={out}/terraform.tfvars.json" in printed
    assert "docker compose" not in printed


def test_check_live_on_aws_probes_the_public_host_with_the_public_ca_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    config = str(EXAMPLES / "aws.peyto.deploy.yaml")
    base = ["-c", config, "--root", str(ROOT)]
    assert cli.main([*base, "render", "--out", str(out)]) == 0
    capsys.readouterr()
    seen: list[list[Probe]] = []

    def fake_run(probes: Sequence[Probe], client: Any) -> list[ProbeResult]:
        seen.append(list(probes))
        return [ProbeResult(p, True, "ok") for p in probes]

    def no_loopback(*_: Any, **__: Any) -> Any:
        raise AssertionError("aws is probed at its real address")

    monkeypatch.setattr(cli, "run_probes", fake_run)
    monkeypatch.setattr(cli, "resolve_to_loopback", no_loopback)
    assert cli.main([*base, "check", "--out", str(out), "--live"]) == 0
    assert seen[0][0].url == "https://peyto.example.com/healthz"
    assert "FAIL" not in capsys.readouterr().out


def test_a_value_error_from_a_command_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(*_: Any, **__: Any) -> int:
        raise ValueError("something odd")

    monkeypatch.setattr(cli, "_render", boom)
    config = str(EXAMPLES / "aws.peyto.deploy.yaml")
    assert cli.main(["-c", config, "--root", str(ROOT), "render"]) == 2
    assert "something odd" in capsys.readouterr().err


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
    (secrets_dir / "dex_config").write_text('{"issuer": "https://peyto.localhost:8443/dex"}')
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

    def fake_run(cmd: list[str], **kwargs: Any) -> _Done:
        if "version" in cmd:
            return _Done(stdout="2.32.4\n")
        calls.append({"cmd": cmd, **kwargs})
        return _Done()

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


def _rendered(cloud_cfg: Path, tmp_path: Path) -> tuple[list[str], Path]:
    out = tmp_path / "out"
    base = ["-c", str(cloud_cfg), "--root", str(ROOT)]
    assert cli.main([*base, "render", "--out", str(out)]) == 0
    return base, out


def test_check_with_a_missing_compose_cloud_file_exits_2_with_one_line(
    cloud_cfg: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    out = tmp_path / "out"
    base = ["-c", str(cloud_cfg), "--root", str(root)]
    assert cli.main([*base, "render", "--out", str(out)]) == 0
    capsys.readouterr()
    assert cli.main([*base, "check", "--out", str(out)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("peyto-deploy: ") and "compose.cloud.yaml" in err
    assert len(err.strip().splitlines()) == 1


def test_check_with_a_broken_compose_cloud_file_exits_2(
    cloud_cfg: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "compose.cloud.yaml").write_text("secrets: [unclosed\n")
    out = tmp_path / "out"
    base = ["-c", str(cloud_cfg), "--root", str(root)]
    assert cli.main([*base, "render", "--out", str(out)]) == 0
    assert cli.main([*base, "check", "--out", str(out)]) == 2
    assert "compose.cloud.yaml" in capsys.readouterr().err


def test_compose_without_docker_exits_2_with_one_line(
    cloud_cfg: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    base, out = _rendered(cloud_cfg, tmp_path)

    def no_docker(cmd: list[str], **kwargs: Any) -> _Done:
        raise FileNotFoundError(2, "No such file or directory", "docker")

    monkeypatch.setattr(cli.subprocess, "run", no_docker)
    assert cli.main([*base, "compose", "--out", str(out), "--", "ps"]) == 2
    err = capsys.readouterr().err
    assert "docker" in err and len(err.strip().splitlines()) == 1


@pytest.mark.parametrize(
    ("version", "code", "needle"),
    [
        ("2.23.9\n", 2, "2.24"),
        ("2.24.0\n", 0, ""),
        ("v2.32.4-desktop.1\n", 0, ""),
        ("weird\n", 0, "could not read"),
    ],
)
def test_compose_checks_the_compose_version_first(
    cloud_cfg: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    version: str,
    code: int,
    needle: str,
) -> None:
    base, out = _rendered(cloud_cfg, tmp_path)
    ran: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> _Done:
        if "version" in cmd:
            return _Done(stdout=version)
        ran.append(cmd)
        return _Done()

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    assert cli.main([*base, "compose", "--out", str(out), "--", "ps"]) == code
    assert needle in capsys.readouterr().err
    assert bool(ran) is (code == 0)


def test_a_relative_config_path_is_resolved_against_root(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    shutil.copy(EXAMPLES / "dev.peyto.deploy.yaml", root / "my.yaml")
    assert cli.main(["-c", "my.yaml", "--root", str(root), "render"]) == 0
    assert (root / "build" / "deploy" / "peyto" / "peyto.env").is_file()


@pytest.mark.parametrize(
    ("bind", "address"),
    [
        ("127.0.0.1", "127.0.0.1"),
        ("192.168.1.5", "192.168.1.5"),
        ("0.0.0.0", "127.0.0.1"),
        ("::", "127.0.0.1"),
    ],
)
def test_live_probes_resolve_the_host_to_the_bind_address(
    cloud_cfg: Path, bind: str, address: str
) -> None:
    from peyto.deploy.config import load_config

    config = load_config(cloud_cfg)
    config = config.model_copy(
        update={"front_door": config.front_door.model_copy(update={"bind": bind})}
    )
    assert cli.probe_address(config) == address


def test_check_fails_when_the_dex_issuer_port_differs_from_the_deployment(
    cloud_cfg: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from peyto.deploy.check import compose_secret_names

    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    for name in compose_secret_names(ROOT):
        (secrets_dir / name).write_text("x")
    (secrets_dir / "dex_config").write_text('{"issuer": "https://peyto.localhost:9999/dex"}')
    cloud_cfg.write_text(cloud_cfg.read_text().replace("dir: secrets", f"dir: {secrets_dir}"))
    base = ["-c", str(cloud_cfg), "--root", str(ROOT)]
    out = tmp_path / "out"
    assert cli.main([*base, "render", "--out", str(out)]) == 0
    assert cli.main([*base, "check", "--out", str(out)]) == 1
    printed = capsys.readouterr().out
    assert "9999" in printed and "8443" in printed and "--https-port 8443" in printed


# --- The keychain store ------------------------------------------------------------------------


class MemoryKeyring:
    def __init__(self) -> None:
        self.items: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        return self.items.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self.items[(service, username)] = password

    def delete_password(self, service: str, username: str) -> None:
        del self.items[(service, username)]


@pytest.fixture
def keychain_cfg(tmp_path: Path) -> Path:
    path = tmp_path / "peyto.deploy.yaml"
    shutil.copy(EXAMPLES / "cloud-keychain.peyto.deploy.yaml", path)
    return path


@pytest.fixture
def keyring_memory(monkeypatch: pytest.MonkeyPatch) -> MemoryKeyring:
    backend = MemoryKeyring()
    monkeypatch.setattr(cli, "open_keychain", lambda service: KeychainStore(service, backend))
    return backend


def _filled(backend: MemoryKeyring) -> None:
    ensure_local_secrets(KeychainStore("peyto/peyto-cloud", backend), materialize=False)


def test_compose_gives_the_child_the_keychain_secrets_and_leaves_os_environ_alone(
    keychain_cfg: Path,
    tmp_path: Path,
    keyring_memory: MemoryKeyring,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _filled(keyring_memory)
    calls: list[dict[str, Any]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> _Done:
        if "version" in cmd:
            return _Done(stdout="2.32.4\n")
        calls.append({"cmd": cmd, **kwargs})
        return _Done()

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    out = tmp_path / "out"
    base = ["-c", str(keychain_cfg), "--root", str(ROOT)]
    assert cli.main([*base, "render", "--out", str(out)]) == 0
    assert cli.main([*base, "compose", "--out", str(out), "--", "ps"]) == 0
    env = calls[0]["env"]
    assert env["PEYTO_SECRET_DSN_API"] == keyring_memory.items[("peyto/peyto-cloud", "dsn_api")]
    assert "peyto.localhost:8443/dex" in env["PEYTO_SECRET_DEX_CONFIG"]  # derived at use
    assert calls[0]["cmd"][:2] == ["docker", "compose"]
    assert "PEYTO_SECRET_DSN_API" not in os.environ


def test_compose_stops_and_points_at_init_when_the_keychain_lacks_a_secret(
    keychain_cfg: Path,
    tmp_path: Path,
    keyring_memory: MemoryKeyring,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _filled(keyring_memory)
    del keyring_memory.items[("peyto/peyto-cloud", "dsn_api")]
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd, **kw: _Done(stdout="2.32.4\n"))
    out = tmp_path / "out"
    base = ["-c", str(keychain_cfg), "--root", str(ROOT)]
    cli.main([*base, "render", "--out", str(out)])
    assert cli.main([*base, "compose", "--out", str(out), "--", "ps"]) == 1
    err = capsys.readouterr().err
    assert "dsn_api" in err and "peyto-secrets init" in err


def test_check_names_a_secret_missing_from_the_keychain(
    keychain_cfg: Path,
    tmp_path: Path,
    keyring_memory: MemoryKeyring,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _filled(keyring_memory)
    del keyring_memory.items[("peyto/peyto-cloud", "dsn_api")]
    out = tmp_path / "out"
    base = ["-c", str(keychain_cfg), "--root", str(ROOT)]
    cli.main([*base, "render", "--out", str(out)])
    assert cli.main([*base, "check", "--out", str(out)]) == 1
    printed = capsys.readouterr().out
    assert "missing secret: dsn_api" in printed
    assert "missing secret: dex_config" not in printed  # derived at use


def test_check_passes_when_the_keychain_holds_every_secret(
    keychain_cfg: Path, tmp_path: Path, keyring_memory: MemoryKeyring
) -> None:
    _filled(keyring_memory)
    out = tmp_path / "out"
    base = ["-c", str(keychain_cfg), "--root", str(ROOT)]
    cli.main([*base, "render", "--out", str(out)])
    assert cli.main([*base, "check", "--out", str(out)]) == 0


def test_the_live_tls_context_trusts_the_stored_ca_without_a_file(
    keychain_cfg: Path, keyring_memory: MemoryKeyring, monkeypatch: pytest.MonkeyPatch
) -> None:
    _filled(keyring_memory)
    seen: dict[str, Any] = {}

    def spy(*args: Any, **kwargs: Any) -> object:
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(cli.ssl, "create_default_context", spy)
    cli._tls(cli.load_config(keychain_cfg), ROOT)
    assert seen == {"cadata": keyring_memory.items[("peyto/peyto-cloud", "ca.crt")]}


def test_a_keychain_that_cannot_be_opened_exits_2_with_one_line(
    keychain_cfg: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def broken(service: str) -> KeychainStore:
        raise cli.StoreError("no OS keychain is available here (headless?); use --store file")

    monkeypatch.setattr(cli, "open_keychain", broken)
    out = tmp_path / "out"
    base = ["-c", str(keychain_cfg), "--root", str(ROOT)]
    cli.main([*base, "render", "--out", str(out)])
    assert cli.main([*base, "check", "--out", str(out)]) == 2
    assert "no OS keychain" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["render", "check"])
@pytest.mark.parametrize(
    ("target", "store", "sso"), [("azure", "azure", "entra"), ("gcp", "gcp", "google")]
)
def test_a_planned_target_stops_with_the_planned_message(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
    target: str,
    store: str,
    sso: str,
) -> None:
    section = {
        "azure": "azure: {subscription_id: s, location: l, resource_group: r}",
        "gcp": "gcp: {project_id: p, region: r}",
    }[target]
    cfg = tmp_path / "peyto.deploy.yaml"
    cfg.write_text(
        f"version: 1\nname: prod\ntarget: {target}\nsecrets: {{store: {store}}}\n"
        f"sso: {{provider: {sso}}}\n{section}\n"
    )
    assert cli.main(["-c", str(cfg), "--root", str(tmp_path), command]) != 0
    err = capsys.readouterr().err
    assert f"target {target} is planned (I-41)" in err
    assert "Traceback" not in err
    assert not (tmp_path / "build").exists()


def test_check_prints_the_ecs_cost_note(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out"
    config = EXAMPLES / "aws-ecs.peyto.deploy.yaml"
    base = ["-c", str(config), "--root", str(ROOT)]
    assert cli.main([*base, "render", "--out", str(out)]) == 0
    capsys.readouterr()
    assert cli.main([*base, "check", "--out", str(out)]) == 0
    assert "$45 a month" in capsys.readouterr().out
