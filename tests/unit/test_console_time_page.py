"""``/time`` page input bounds and defaults (no database needed)."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from peyto.console.app import create_app
from peyto.console.auth import AuthMode

BANNER = 'class="banner"'


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(None, auth_mode=AuthMode.NONE))


def _calendar(**extra: str) -> dict[str, str]:
    return {"kind": "calendar", "tz": "UTC", "lag": "1h", "window": "7d", **extra}


def test_calendar_range_over_cap_is_rejected_fast(client: TestClient) -> None:
    started = time.monotonic()
    r = client.get("/time", params=_calendar(first="0001-01-01", last="9999-12-31"))
    assert time.monotonic() - started < 5
    assert r.status_code == 200
    assert BANNER in r.text and "at most" in r.text


def test_calendar_defaults_render_a_preview(client: TestClient) -> None:
    r = client.get("/time", params={"kind": "calendar"})
    assert r.status_code == 200
    assert BANNER not in r.text and "Targets" in r.text


@pytest.mark.parametrize(
    "params",
    [
        {"at": "9999-12-31T23:30", "window": "1h"},
        {"at": "1800-01-01T00:00"},
        {"lag": "999999999d"},
        {"lag": "400d"},
    ],
)
def test_out_of_range_inputs_show_banner_not_500(
    client: TestClient, params: dict[str, str]
) -> None:
    r = client.get("/time", params={"kind": "fixed", "every": "10m", **params})
    assert r.status_code == 200
    assert BANNER in r.text


def test_every_console_response_carries_the_security_headers() -> None:
    client = TestClient(create_app(None, auth_mode=AuthMode.NONE))
    for path in ("/time", "/healthz", "/nope"):
        headers = client.get(path).headers
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["x-frame-options"] == "DENY"
        assert headers["referrer-policy"] == "no-referrer"
        assert "frame-ancestors 'none'" in headers["content-security-policy"]
