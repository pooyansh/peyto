from pathlib import Path
from typing import Any

import pytest

from peyto import migrate


class FakeConn:
    def __enter__(self) -> "FakeConn":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


@pytest.fixture
def connected(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    def fake_connect(dsn: str, **_: Any) -> FakeConn:
        seen.append(dsn)
        return FakeConn()

    monkeypatch.setattr(migrate.psycopg, "connect", fake_connect)
    monkeypatch.setattr(migrate, "apply_directory", lambda conn, directory: 0)
    return seen


def test_dsn_from_a_file_variable_is_used_for_the_app_database(
    connected: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "dsn").write_text("postgresql://su:pw@app-db/app\n")
    monkeypatch.setenv("PEYTO_MIGRATE_APP_DSN_FILE", str(tmp_path / "dsn"))
    assert migrate.main(["--dir", "migrations"]) == 0
    assert connected == ["postgresql://su:pw@app-db/app"]


def test_features_directory_reads_the_features_dsn(
    connected: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PEYTO_MIGRATE_APP_DSN", "app")
    monkeypatch.setenv("PEYTO_MIGRATE_FEATURES_DSN", "feat")
    assert migrate.main(["--dir", "features"]) == 0
    assert connected == ["feat"]


def test_explicit_dsn_wins(connected: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PEYTO_MIGRATE_APP_DSN", "env")
    assert migrate.main(["--dsn", "explicit", "--dir", "migrations"]) == 0
    assert connected == ["explicit"]


def test_missing_dsn_exits_2(connected: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PEYTO_MIGRATE_APP_DSN", raising=False)
    with pytest.raises(SystemExit) as err:
        migrate.main(["--dir", "migrations"])
    assert err.value.code == 2 and connected == []
