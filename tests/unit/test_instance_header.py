"""The X-Peyto-Instance response header that tells replicas apart behind the proxy."""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from peyto.api.app import create_app as create_api
from peyto.api.instance import INSTANCE_HEADER, add_instance_header
from peyto.api.settings import ApiSettings

sys.path.insert(0, str(Path(__file__).parent / "serve"))
from serve_fakes import Env


def test_header_name_is_x_peyto_instance() -> None:
    assert INSTANCE_HEADER == "X-Peyto-Instance"


def test_helper_adds_the_given_instance_id_to_every_response() -> None:
    app = FastAPI()

    @app.get("/ping")
    def ping() -> dict[str, str]:
        return {"ok": "yes"}

    add_instance_header(app, "replica-7")
    client = TestClient(app)

    assert client.get("/ping").headers[INSTANCE_HEADER] == "replica-7"
    assert client.get("/missing").headers[INSTANCE_HEADER] == "replica-7"  # 404s carry it too


def test_helper_defaults_to_the_hostname() -> None:
    app = FastAPI()
    add_instance_header(app)

    assert TestClient(app).get("/x").headers[INSTANCE_HEADER] == socket.gethostname()


def test_api_responses_carry_the_hostname() -> None:
    app = create_api(settings=ApiSettings(dsn="postgresql://unused/db"), registry=None)

    got = TestClient(app).get("/healthz")  # no lifespan: no database is touched

    assert got.headers[INSTANCE_HEADER] == socket.gethostname()


def test_serve_responses_carry_the_hostname() -> None:
    got = TestClient(Env().app).get("/healthz")

    assert got.status_code == 200
    assert got.headers[INSTANCE_HEADER] == socket.gethostname()


@pytest.mark.parametrize("path", ["/healthz", "/v1/online/forecast"])
def test_serve_error_responses_carry_it_too(path: str) -> None:
    got = TestClient(Env().app).get(path)

    assert INSTANCE_HEADER in got.headers
