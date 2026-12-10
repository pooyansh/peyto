"""Where peyto-secrets keeps values: a folder of files (CI) or the OS keychain."""

from __future__ import annotations

from pathlib import Path

import keyring
import pytest
from keyring.backends import fail

from peyto.secrets_cli.stores import INDEX_ITEM, FileStore, KeychainStore, StoreError, open_keychain


class MemoryKeyring:
    def __init__(self) -> None:
        self.items: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        return self.items.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self.items[(service, username)] = password

    def delete_password(self, service: str, username: str) -> None:
        del self.items[(service, username)]


def _mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def test_file_store_round_trips_values_exactly_in_a_private_folder(tmp_path: Path) -> None:
    store = FileStore(tmp_path / "s")
    store.put("dsn_api", "postgresql://a\n")
    assert store.get("dsn_api") == "postgresql://a\n"
    assert _mode(tmp_path / "s") == 0o700


@pytest.mark.parametrize(
    ("name", "mode"),
    [
        ("dsn_api", 0o644),  # read by uid 10001 in a container
        ("dex_config", 0o644),
        ("demo_password_admin", 0o600),
        ("demo_hash_admin", 0o600),
        ("ca.key", 0o600),
    ],
)
def test_file_store_modes_follow_who_reads_the_file(tmp_path: Path, name: str, mode: int) -> None:
    store = FileStore(tmp_path)
    store.put(name, "x")
    assert _mode(tmp_path / name) == mode


def test_file_store_brings_an_older_file_to_its_mode_on_read(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    store.put("dsn_api", "x")
    (tmp_path / "dsn_api").chmod(0o600)
    store.get("dsn_api")
    assert _mode(tmp_path / "dsn_api") == 0o644


def test_file_store_names_are_sorted_and_skip_temporary_files(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    store.put("b", "1")
    store.put("a", "2")
    (tmp_path / ".a.tmp").write_text("x")
    assert store.names() == ["a", "b"]
    assert store.get("missing") is None


def test_keychain_store_keeps_an_index_because_keyring_cannot_list() -> None:
    backend = MemoryKeyring()
    store = KeychainStore("peyto/t", backend)
    store.put("b", "2")
    store.put("a", "1")
    store.put("a", "1b")
    assert store.names() == ["a", "b"]
    assert store.get("a") == "1b"
    assert ("peyto/t", INDEX_ITEM) in backend.items


def test_keychain_store_clear_removes_items_and_index() -> None:
    backend = MemoryKeyring()
    store = KeychainStore("peyto/t", backend)
    store.put("a", "1")
    store.clear()
    assert backend.items == {}


def test_a_keychain_error_is_a_store_error_without_the_message() -> None:
    class Broken(MemoryKeyring):
        def get_password(self, service: str, username: str) -> str | None:
            raise RuntimeError("s3cr3t")

    with pytest.raises(StoreError) as err:
        KeychainStore("peyto/t", Broken()).get("a")
    assert "s3cr3t" not in str(err.value)


def test_no_os_keychain_points_at_the_file_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(keyring, "get_keyring", lambda: fail.Keyring())
    with pytest.raises(StoreError, match="--store file"):
        open_keychain("peyto/t")


def test_file_store_reads_and_writes_utf8_bytes_without_newline_translation(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    store.put("a", "line1\r\nline2 é")
    assert (tmp_path / "a").read_bytes() == "line1\r\nline2 é".encode()
    assert store.get("a") == "line1\r\nline2 é"


def test_the_index_is_written_before_the_value_so_an_interruption_loses_no_name() -> None:
    class Dies(MemoryKeyring):
        def set_password(self, service: str, username: str, password: str) -> None:
            if username == "a":
                raise RuntimeError("boom")
            super().set_password(service, username, password)

    store = KeychainStore("peyto/t", Dies())
    with pytest.raises(StoreError):
        store.put("a", "1")
    assert store.names() == ["a"]
    assert store.get("a") is None


def test_a_corrupt_index_is_a_store_error() -> None:
    backend = MemoryKeyring()
    backend.items[("peyto/t", INDEX_ITEM)] = "{not json"
    with pytest.raises(StoreError, match="index"):
        KeychainStore("peyto/t", backend).names()


def test_the_index_of_the_whole_catalog_fits_windows_items_with_a_margin() -> None:
    from peyto.secrets_cli.catalog import WINDOWS_ITEM_CHARS, ensure_local_secrets

    backend = MemoryKeyring()
    ensure_local_secrets(KeychainStore("peyto/t", backend), materialize=False)
    index_items = [v for (_, k), v in backend.items.items() if k.startswith(INDEX_ITEM)]
    assert index_items and all(len(v) <= WINDOWS_ITEM_CHARS // 2 for v in index_items)
    assert all(", " not in v for v in index_items)  # compact separators
    assert KeychainStore("peyto/t", backend).names() == sorted(
        k for (_, k) in backend.items if not k.startswith(INDEX_ITEM)
    )


def test_clear_removes_every_index_shard() -> None:
    from peyto.secrets_cli.catalog import ensure_local_secrets

    backend = MemoryKeyring()
    store = KeychainStore("peyto/t", backend)
    ensure_local_secrets(store, materialize=False)
    store.clear()
    assert backend.items == {}
