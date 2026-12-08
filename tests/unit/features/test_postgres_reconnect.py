"""PostgresFeatureSource reconnects through its connect factory."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest

from peyto.features.postgres import PostgresFeatureSource

AS_OF = datetime(2026, 1, 1, tzinfo=UTC)


class _Cursor:
    def __init__(self, conn: _Conn) -> None:
        self._conn = conn

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def execute(self, *_: Any) -> None:
        if self._conn.fail:
            raise psycopg.OperationalError("server closed the connection")

    def fetchall(self) -> list[tuple[Any, ...]]:
        return [("a",), ("b",)]


class _Conn:
    def __init__(self, *, fail: bool = False, closed: bool = False) -> None:
        self.fail = fail
        self.closed = closed

    def close(self) -> None:
        self.closed = True

    def cursor(self) -> _Cursor:
        return _Cursor(self)


def _factory(conns: list[_Conn]) -> Any:
    opened: list[_Conn] = []

    def connect() -> Any:
        conn = conns[len(opened)]
        opened.append(conn)
        return conn

    connect.opened = opened  # type: ignore[attr-defined]
    return connect


def test_factory_opens_lazily_and_reads() -> None:
    connect = _factory([_Conn()])
    source = PostgresFeatureSource(connect=connect)
    assert source.series("d", as_of=AS_OF) == ("a", "b")
    assert len(connect.opened) == 1


def test_closed_connection_is_reopened_before_the_read() -> None:
    connect = _factory([_Conn(), _Conn()])
    source = PostgresFeatureSource(connect=connect)
    source.series("d", as_of=AS_OF)
    connect.opened[0].closed = True  # a blip closes the connection between jobs
    assert source.series("d", as_of=AS_OF) == ("a", "b")
    assert len(connect.opened) == 2


def test_operational_error_reconnects_and_retries_once() -> None:
    connect = _factory([_Conn(fail=True), _Conn()])
    source = PostgresFeatureSource(connect=connect)
    assert source.series("d", as_of=AS_OF) == ("a", "b")
    assert len(connect.opened) == 2


def test_second_operational_error_propagates() -> None:
    connect = _factory([_Conn(fail=True), _Conn(fail=True)])
    source = PostgresFeatureSource(connect=connect)
    with pytest.raises(psycopg.OperationalError):
        source.series("d", as_of=AS_OF)


def test_conn_constructor_does_not_retry() -> None:
    source = PostgresFeatureSource(_Conn(fail=True))  # type: ignore[arg-type]
    with pytest.raises(psycopg.OperationalError):
        source.series("d", as_of=AS_OF)


def test_constructor_requires_exactly_one_of_conn_and_factory() -> None:
    with pytest.raises(ValueError):
        PostgresFeatureSource()
