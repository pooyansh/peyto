"""The disk scan behind the no-plaintext check, and the store-based helpers of the live check."""

from __future__ import annotations

import inspect
import ssl
import sys
from pathlib import Path
from typing import Any

import pytest

from peyto.secrets_cli.catalog import ensure_local_secrets

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import cloud_check  # noqa: E402


class MemoryStore:
    label = "memory"

    def __init__(self) -> None:
        self.items: dict[str, str] = {}

    def get(self, name: str) -> str | None:
        return self.items.get(name)

    def put(self, name: str, value: str) -> None:
        self.items[name] = value

    def names(self) -> list[str]:
        return sorted(self.items)


def _filled() -> MemoryStore:
    store = MemoryStore()
    ensure_local_secrets(store, https_port=int(cloud_check.HTTPS_PORT), materialize=False)
    return store


def test_scan_finds_a_value_in_any_file_and_reports_only_the_path(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("nothing here")
    (tmp_path / "deep").mkdir()
    (tmp_path / "deep" / "b.log").write_text("dsn=postgresql://u:VALUE-1234567890abcdef@h/db")
    hits = cloud_check.files_containing(tmp_path, ["VALUE-1234567890abcdef"])
    assert hits == [tmp_path / "deep" / "b.log"]


def test_scan_skips_the_virtualenv_git_and_short_values(tmp_path: Path) -> None:
    for skipped in (".venv", ".git"):
        (tmp_path / skipped).mkdir()
        (tmp_path / skipped / "x").write_text("VALUE-1234567890abcdef")
    (tmp_path / "c").write_text("abc")
    assert cloud_check.files_containing(tmp_path, ["VALUE-1234567890abcdef", "abc"]) == []


def test_scan_finds_a_value_in_binary_files_and_skips_big_ones(tmp_path: Path) -> None:
    (tmp_path / "bin").write_bytes(b"\x00\xff" + b"VALUE-1234567890abcdef" + b"\x00")
    big = tmp_path / "big"
    big.write_bytes(b"VALUE-1234567890abcdef" + b"0" * (cloud_check.SCAN_MAX_BYTES + 1))
    assert cloud_check.files_containing(tmp_path, ["VALUE-1234567890abcdef"]) == [tmp_path / "bin"]


def test_no_helper_takes_a_secrets_folder_or_a_ca_path() -> None:
    for name, fn in inspect.getmembers(cloud_check, inspect.isfunction):
        if fn.__module__ != cloud_check.__name__:
            continue
        params = inspect.signature(fn).parameters
        assert "secrets_dir" not in params, name
        # files_containing(root, ...) scans a folder
        assert all(
            p.annotation not in (Path, "Path") for p in params.values() if p.name != "root"
        ), name


def test_secret_values_and_leaks_come_from_the_store() -> None:
    store = _filled()
    values = cloud_check._secret_values(store)
    assert set(cloud_check.MINIO_SECRETS) <= set(values)
    assert all(len(v) > cloud_check.MIN_SECRET_LEN for v in values.values())
    password = store.items["role_password_api_role"]
    assert "role_password_api_role" in cloud_check._leaked(store, f"log: {password} end")
    assert cloud_check._leaked(store, "nothing secret here") == []


def test_a_missing_secret_is_named_without_a_value() -> None:
    store = _filled()
    del store.items["ca.crt"]
    with pytest.raises(SystemExit, match=r"ca\.crt"):
        cloud_check._need(store, "ca.crt")


def test_the_tls_client_trusts_the_stored_ca_without_a_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _filled()
    seen: dict[str, Any] = {}
    real = ssl.create_default_context

    def spy(*args: Any, **kwargs: Any) -> ssl.SSLContext:
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(cloud_check.ssl, "create_default_context", spy)
    with cloud_check._client(store.items["ca.crt"]):
        pass
    assert seen == {"cadata": store.items["ca.crt"]}


def test_the_keychain_stack_runs_compose_with_the_rendered_files_and_the_secret_variables(
    tmp_path: Path,
) -> None:
    store = _filled()
    stack = cloud_check.keychain_stack(store, "peyto/peyto-cloudcheck-test", str(tmp_path))
    assert stack.base[:4] == ["docker", "compose", "-p", cloud_check.PROJECT]
    assert (tmp_path / "compose.peyto.yaml").is_file()
    assert "environment: PEYTO_SECRET_DSN_API" in (tmp_path / "compose.peyto.yaml").read_text()
    assert stack.env["PEYTO_SECRET_DSN_API"] == store.items["dsn_api"]
    assert "peyto.localhost:18443/dex" in stack.env["PEYTO_SECRET_DEX_CONFIG"]
    assert "PEYTO_SECRETS_HOST_DIR" not in stack.env


def test_the_file_stack_points_compose_at_the_store_folder(tmp_path: Path) -> None:
    from peyto.secrets_cli.stores import FileStore

    stack = cloud_check.file_stack(FileStore(tmp_path / "s"))
    assert stack.env["PEYTO_SECRETS_HOST_DIR"] == str(tmp_path / "s")
    assert stack.base[-2:] == ["-f", "compose.cloud.yaml"]


def test_the_repo_scan_state_notices_a_touched_secrets_folder(tmp_path: Path) -> None:
    before = cloud_check.folder_state(tmp_path / "secrets")
    assert before == []
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "x").write_text("1")
    assert cloud_check.folder_state(tmp_path / "secrets") != before


class MemoryKeyring:
    def __init__(self) -> None:
        self.items: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        return self.items.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self.items[(service, username)] = password

    def delete_password(self, service: str, username: str) -> None:
        del self.items[(service, username)]


def _failing_fill(monkeypatch: pytest.MonkeyPatch) -> None:
    def fill(store: Any, **kwargs: Any) -> list[str]:
        store.put("dsn_api", "partial-value-1234567890")
        raise RuntimeError("fill died")

    monkeypatch.setattr(cloud_check, "ensure_local_secrets", fill)


def test_the_throwaway_keychain_is_cleared_when_filling_it_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from peyto.secrets_cli.stores import KeychainStore

    backend = MemoryKeyring()
    store = KeychainStore("peyto/x", backend)
    _failing_fill(monkeypatch)
    with pytest.raises(RuntimeError):
        cloud_check._with_store(store, "keychain", str(tmp_path), False, [])
    assert backend.items == {}


def test_keep_leaves_the_keychain_and_prints_its_namespace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from peyto.secrets_cli.stores import KeychainStore

    backend = MemoryKeyring()
    store = KeychainStore("peyto/x", backend)
    _failing_fill(monkeypatch)
    with pytest.raises(RuntimeError):
        cloud_check._with_store(store, "keychain", str(tmp_path), True, [])
    assert backend.items
    assert "peyto/x" in capsys.readouterr().out
