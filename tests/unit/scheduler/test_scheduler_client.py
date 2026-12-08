"""ApiClient: retries 5xx and connection errors with backoff, never a 4xx."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import httpx
import pytest

from peyto.scheduler.client import ApiClient, ApiRejected, ApiUnavailable

CHAIN = str(uuid4())
CREATED = {"chain_id": CHAIN, "origin": "2026-12-07T11:50:00Z", "created": True}
AT = datetime(2026, 12, 7, 13, 0, tzinfo=UTC)


class Script:
    """A mock transport answering from a list, recording requests and sleeps."""

    def __init__(self, *answers: httpx.Response | Exception) -> None:
        self.answers = list(answers)
        self.requests: list[httpx.Request] = []
        self.sleeps: list[float] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def client(self, retries: int = 3) -> ApiClient:
        http = httpx.Client(base_url="http://api", transport=httpx.MockTransport(self))
        return ApiClient("http://api", "pk_x", http=http, retries=retries, sleep=self.sleeps.append)


def test_post_chain_sends_the_key_and_the_scheduled_instant() -> None:
    script = Script(httpx.Response(201, json=CREATED))
    out = script.client().post_chain("s", ["predict"], scheduled_at=AT)
    assert (out.created, str(out.chain_id)) == (True, CHAIN)
    request = script.requests[0]
    assert request.headers["X-API-Key"] == "pk_x"
    assert (
        request.read()
        == b'{"spec":"s","steps":["predict"],"scheduled_at":"2026-12-07T13:00:00+00:00"}'
    )


def test_server_errors_are_retried_with_doubling_backoff() -> None:
    script = Script(
        httpx.Response(503, json={"detail": "database unavailable"}),
        httpx.ConnectError("refused"),
        httpx.Response(200, json={**CREATED, "created": False}),
    )
    out = script.client().post_chain("s", ["predict"], scheduled_at=AT)
    assert out.created is False
    assert len(script.requests) == 3
    assert script.sleeps == [1.0, 2.0]


def test_a_client_error_is_never_retried() -> None:
    script = Script(httpx.Response(422, json={"detail": "bad origin"}), httpx.Response(201))
    with pytest.raises(ApiRejected, match="bad origin") as info:
        script.client().post_chain("s", ["predict"], scheduled_at=AT)
    assert info.value.status == 422
    assert len(script.requests) == 1 and script.sleeps == []


def test_giving_up_raises_unavailable_after_the_configured_attempts() -> None:
    script = Script(*[httpx.Response(500, text="boom")] * 2)
    with pytest.raises(ApiUnavailable, match="after 2 attempts"):
        script.client(retries=2).chain(CHAIN)
    assert len(script.requests) == 2 and script.sleeps == [1.0]


def test_origins_follow_the_page_cursor() -> None:
    script = Script(
        httpx.Response(200, json={"items": ["2026-12-07T00:00:00Z"], "next_cursor": "c1"}),
        httpx.Response(200, json={"items": ["2026-12-07T00:10:00Z"], "next_cursor": None}),
    )
    got = script.client().origins("s", AT, AT)
    assert [o.minute for o in got] == [0, 10]
    assert script.requests[1].url.params["cursor"] == "c1"
