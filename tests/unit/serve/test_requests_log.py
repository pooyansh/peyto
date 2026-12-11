"""The request log row: the response as sent, and the target in its own column."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

from peyto.serve.requests_log import RequestRecord, postgres_request_log

ORIGIN = datetime(2026, 12, 8, 11, 50, tzinfo=UTC)


class FakePool:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    @contextmanager
    def connection(self) -> Any:
        pool = self

        class Conn:
            def execute(self, query: str, params: tuple[Any, ...]) -> None:
                pool.calls.append((query, params))

        yield Conn()


def _record(target: datetime | None) -> RequestRecord:
    return RequestRecord(
        spec="s", origin=ORIGIN, model_version=1, series=("a",), response={"h": 2}, target=target
    )


def test_the_target_is_written_in_utc_and_the_response_is_untouched() -> None:
    pool = FakePool()
    local = datetime(2026, 12, 8, 7, 14, tzinfo=timezone(timedelta(hours=-5)))

    postgres_request_log(pool)(_record(local))  # type: ignore[arg-type]

    query, params = pool.calls[0]
    assert "target" in query
    assert params[-1] == datetime(2026, 12, 8, 12, 14, tzinfo=UTC)
    assert params[-1].utcoffset() == timedelta(0)
    assert json.loads(params[-2]) == {"h": 2}


def test_without_a_target_the_column_is_null() -> None:
    pool = FakePool()

    postgres_request_log(pool)(_record(None))  # type: ignore[arg-type]

    assert pool.calls[0][1][-1] is None
