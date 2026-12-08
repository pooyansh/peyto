"""WebhookNotifier: payload schema, one retry, failure surfaced."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx
import pytest

from peyto.monitor.alerts import AlertPayload, NotifyError, WebhookNotifier

T0 = datetime(2026, 12, 8, 12, tzinfo=UTC)
URL = "https://hooks.example.test/alert"


def _payload() -> AlertPayload:
    return AlertPayload(
        rule="r",
        key="s/predict",
        state="open",
        severity="critical",
        first_seen=T0,
        last_seen=T0,
        details={"value": 2.0},
    )


def test_send_posts_documented_schema() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200)

    WebhookNotifier(transport=httpx.MockTransport(handler)).send(URL, _payload())
    assert len(seen) == 1
    assert str(seen[0].url) == URL
    assert json.loads(seen[0].content) == {
        "rule": "r",
        "key": "s/predict",
        "state": "open",
        "severity": "critical",
        "first_seen": "2026-12-08T12:00:00Z",
        "last_seen": "2026-12-08T12:00:00Z",
        "details": {"value": 2.0},
    }


def test_send_retries_once_after_a_server_error() -> None:
    codes = iter([500, 200])
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(next(codes))

    WebhookNotifier(transport=httpx.MockTransport(handler)).send(URL, _payload())
    assert len(calls) == 2


def test_send_raises_after_the_retry_fails() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ConnectError("down")

    with pytest.raises(NotifyError, match="r/s/predict"):
        WebhookNotifier(transport=httpx.MockTransport(handler)).send(URL, _payload())
    assert len(calls) == 2
