"""peyto-secrets init | list | exec."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from peyto.secrets_cli import cli
from peyto.secrets_cli.stores import KeychainStore

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "deploy" / "examples"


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
def keyring_memory(monkeypatch: pytest.MonkeyPatch) -> MemoryKeyring:
    backend = MemoryKeyring()
    monkeypatch.setattr(cli, "open_keychain", lambda service: KeychainStore(service, backend))
    return backend


# Tests that pass no `-c` run in an empty folder (`monkeypatch.chdir(tmp_path)`): the default
# `peyto.deploy.yaml` is read from the working directory, and the repo's own file must not leak in.


def test_init_with_the_file_store_prints_names_never_values(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "s"
    assert cli.main(["init", "--store", "file", "--dir", str(folder)]) == 0
    out = capsys.readouterr().out
    assert "wrote dsn_api" in out
    assert (folder / "dsn_api").read_text() not in out
    for path in folder.iterdir():
        content = path.read_text().strip()
        if content and path.suffix not in {".crt", ".key"}:
            assert content not in out


def test_init_uses_the_deployment_namespace_and_writes_no_file(
    tmp_path: Path, keyring_memory: MemoryKeyring, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "peyto.deploy.yaml"
    shutil.copy(EXAMPLES / "cloud-keychain.peyto.deploy.yaml", cfg)
    monkeypatch.chdir(tmp_path)
    assert cli.main(["-c", str(cfg), "init"]) == 0
    assert ("peyto/peyto-cloud", "dsn_api") in keyring_memory.items
    assert ("peyto/peyto-cloud", "dex_config") not in keyring_memory.items  # derived at use
    assert sorted(p.name for p in tmp_path.iterdir()) == ["peyto.deploy.yaml"]


def test_exec_builds_dex_config_with_the_deployments_https_port(
    tmp_path: Path, keyring_memory: MemoryKeyring
) -> None:
    cfg = tmp_path / "d.yaml"
    cfg.write_text(
        (EXAMPLES / "cloud-keychain.peyto.deploy.yaml")
        .read_text()
        .replace("https_port: 8443", "https_port: 18443")
    )
    assert cli.main(["-c", str(cfg), "init"]) == 0
    code = (
        "import os, sys; "
        "sys.exit(0 if 'peyto.localhost:18443/dex' in os.environ['PEYTO_SECRET_DEX_CONFIG'] else 3)"
    )
    assert cli.main(["-c", str(cfg), "exec", "--", sys.executable, "-c", code]) == 0


def test_list_shows_present_derived_and_missing_names(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    keyring_memory: MemoryKeyring,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "s"
    cli.main(["init", "--store", "file", "--dir", str(folder)])
    (folder / "dsn_api").unlink()
    capsys.readouterr()
    assert cli.main(["list", "--store", "file", "--dir", str(folder)]) == 1
    out = capsys.readouterr().out
    assert "missing  dsn_api" in out
    assert "present  dsn_serve" in out
    cli.main(["init", "--store", "keychain"])
    capsys.readouterr()
    assert cli.main(["list", "--store", "keychain"]) == 0
    assert "derived  dex_config" in capsys.readouterr().out


def test_exec_hands_the_secrets_to_the_child_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "s"
    cli.main(["init", "--store", "file", "--dir", str(folder)])
    code = (
        "import os, sys; "
        "sys.exit(0 if os.environ['PEYTO_SECRET_DSN_API'].startswith('postgresql://') else 3)"
    )
    base = ["exec", "--store", "file", "--dir", str(folder), "--"]
    assert cli.main([*base, sys.executable, "-c", code]) == 0
    assert "PEYTO_SECRET_DSN_API" not in os.environ


def test_exec_returns_the_child_exit_code_and_127_for_an_unknown_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "s"
    cli.main(["init", "--store", "file", "--dir", str(folder)])
    base = ["exec", "--store", "file", "--dir", str(folder), "--"]
    assert cli.main([*base, sys.executable, "-c", "raise SystemExit(5)"]) == 5
    assert cli.main([*base, "no-such-command-peyto"]) == 127


def test_exec_on_an_empty_store_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert cli.main(["exec", "--store", "file", "--dir", str(tmp_path / "e"), "--", "true"]) == 2
    assert "peyto-secrets init" in capsys.readouterr().err


def test_exec_names_a_missing_derivation_input_without_a_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "s"
    cli.main(["init", "--store", "file", "--dir", str(folder)])
    (folder / "dex_config").unlink()
    (folder / "dex_client_secret").unlink()
    capsys.readouterr()
    assert cli.main(["exec", "--store", "file", "--dir", str(folder), "--", "true"]) == 2
    assert "dex_client_secret" in capsys.readouterr().err


def test_a_deployment_without_secrets_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["-c", str(EXAMPLES / "dev.peyto.deploy.yaml"), "init"]) == 2
    assert "needs no secrets" in capsys.readouterr().err


def test_force_prints_the_warning_about_database_passwords_and_a_plain_run_does_not(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    base = ["init", "--store", "file", "--dir", str(tmp_path / "s")]
    cli.main(base)
    assert "--force" not in capsys.readouterr().err
    cli.main([*base, "--force"])
    err = capsys.readouterr().err
    assert "empty volume" in err and "down -v" in err and "ALTER ROLE" in err


# --- Review fixes ----------------------------------------------------------------------------


def _file_store(tmp_path: Path) -> cli.FileStore:
    store = cli.FileStore(tmp_path / "s")
    cli.ensure_local_secrets(store)
    return store


def test_secret_env_exports_only_what_the_compose_overlay_maps(tmp_path: Path) -> None:
    env = cli.secret_env(_file_store(tmp_path), https_port=8443)
    assert "PEYTO_SECRET_DSN_API" in env and "PEYTO_SECRET_DEX_CONFIG" in env
    assert "PEYTO_SECRET_CA_KEY" not in env
    assert not [
        k for k in env if k.startswith(("PEYTO_SECRET_DEMO_PASSWORD", "PEYTO_SECRET_DEMO_HASH"))
    ]


def test_an_empty_alert_webhook_is_exported_as_a_newline_the_reader_strips(
    tmp_path: Path,
) -> None:
    """Compose creates no file for an empty value; one newline makes a file that reads as ''."""
    from peyto.config.secrets import apply_secrets

    env = cli.secret_env(_file_store(tmp_path), https_port=8443)
    assert env["PEYTO_SECRET_ALERT_WEBHOOK"] == "\n"
    path = tmp_path / "hook"
    path.write_text(env["PEYTO_SECRET_ALERT_WEBHOOK"])
    assert apply_secrets({"PEYTO_ALERT_WEBHOOK_FILE": str(path)})["PEYTO_ALERT_WEBHOOK"] == ""


def test_a_stored_item_missing_from_the_keychain_index_is_still_exported() -> None:
    backend = MemoryKeyring()
    store = KeychainStore("peyto/t", backend)
    cli.ensure_local_secrets(store, materialize=False)
    backend.items[("peyto/t", "__peyto_index__")] = "[]"
    assert cli.secret_env(store, https_port=8443)["PEYTO_SECRET_DSN_API"].startswith("postgresql")


def test_exec_always_exports_the_dex_config_for_the_given_port(tmp_path: Path) -> None:
    store = _file_store(tmp_path)
    env = cli.secret_env(store, https_port=18443)
    assert "peyto.localhost:18443/dex" in env["PEYTO_SECRET_DEX_CONFIG"]
    assert "8443/dex" in (store.get("dex_config") or "")


def test_a_relative_secrets_dir_resolves_against_root_like_peyto_deploy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from peyto.deploy.config import resolve_dir

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    root = tmp_path / "repo"
    root.mkdir()
    assert cli.main(["--root", str(root), "init", "--store", "file", "--dir", "s"]) == 0
    assert (root / "s" / "dsn_api").is_file()
    assert resolve_dir("s", root) == root / "s"
    assert not (elsewhere / "s").exists()


def test_the_https_port_falls_back_to_the_environment_then_8443(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    ns = cli._parser().parse_args(["list"])
    monkeypatch.delenv("PEYTO_HTTPS_PORT", raising=False)
    assert cli._settings(ns).https_port == 8443
    monkeypatch.setenv("PEYTO_HTTPS_PORT", "9443")
    assert cli._settings(ns).https_port == 9443
