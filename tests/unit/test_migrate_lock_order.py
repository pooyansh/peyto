"""peyto-migrate takes the advisory lock before it touches the tracking table."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from peyto.migrate import apply_directory


class _Result:
    def fetchall(self) -> list[Any]:
        return []


class _Conn:
    def __init__(self) -> None:
        self.statements: list[str] = []

    def execute(self, query: str, *_: Any) -> _Result:
        self.statements.append(query)
        return _Result()


def test_advisory_lock_is_taken_before_the_tracking_ddl(tmp_path: Path) -> None:
    conn = _Conn()
    assert apply_directory(conn, tmp_path) == 0  # type: ignore[arg-type]
    kinds = [
        "lock"
        if "pg_advisory_lock" in q
        else "ddl"
        if "CREATE TABLE" in q
        else "unlock"
        if "pg_advisory_unlock" in q
        else "other"
        for q in conn.statements
    ]
    assert kinds.index("lock") < kinds.index("ddl") < kinds.index("unlock")
