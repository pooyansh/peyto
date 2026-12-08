"""peyto-worker exits 2 (bad config) when the Feast source cannot be built."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from sqlalchemy.exc import OperationalError

from peyto.worker.cli import EXIT_BAD_CONFIG, main


@pytest.fixture(autouse=True)
def feast_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name, value in {
        "PEYTO_APP_DSN": "postgresql://unused",
        "PEYTO_REGISTRY": "filesystem",
        "PEYTO_REGISTRY_ROOT": str(tmp_path / "reg"),
        "PEYTO_WORKDIR": str(tmp_path / "work"),
        "PEYTO_FEATURE_SOURCE": "feast",
        "FEAST_PG_HOST": "h",
        "FEAST_PG_DB": "d",
        "FEAST_PG_USER": "u",
    }.items():
        monkeypatch.setenv(name, value)


def test_missing_feast_extra_exits_with_bad_config(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "feast", None)  # makes `import feast` raise ImportError
    assert main(["--queue", "experiment", "--once"]) == EXIT_BAD_CONFIG
    assert "feast" in capsys.readouterr().err


def test_registry_database_error_exits_with_bad_config(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import feast

    def broken(config: object) -> object:
        raise OperationalError("connect", {}, Exception("refused"))

    monkeypatch.setattr(feast, "FeatureStore", broken)
    monkeypatch.setattr("psycopg.connect", lambda *a, **k: _Closeable())
    assert main(["--queue", "experiment", "--once"]) == EXIT_BAD_CONFIG
    assert "refused" in capsys.readouterr().err


class _Closeable:
    def close(self) -> None:
        return None
