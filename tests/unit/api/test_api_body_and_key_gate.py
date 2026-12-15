"""Spec bodies are limited and never parsed before authentication; junk keys cost no connection."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from peyto.api.app import create_app
from peyto.api.body_limit import BodyLimitMiddleware
from peyto.api.settings import DEFAULT_MAX_BODY_BYTES, ApiSettings
from peyto.registry import FilesystemRegistry

LIMIT = 2048
UNREACHABLE_DSN = "postgresql://nobody@127.0.0.1:1/none?connect_timeout=1"
GOOD_SHAPE_KEY = "pk_" + "0" * 64


class Item(BaseModel):
    name: str


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    settings = ApiSettings(dsn=UNREACHABLE_DSN, max_body_bytes=LIMIT)
    app = create_app(settings, registry=FilesystemRegistry(str(tmp_path)))
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("route", ["/v1/specs", "/v1/specs:validate"])
def test_spec_post_without_key_and_broken_yaml_is_401_not_422(
    client: TestClient, route: str
) -> None:
    response = client.post(route, content="a: [", headers={"content-type": "application/yaml"})
    assert response.status_code == 401


@pytest.mark.parametrize("key", ["", "bad", "pk_short", "PK_" + "0" * 64, "pk_" + "G" * 64])
def test_malformed_keys_are_401_without_touching_the_database(
    client: TestClient, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_: Any, **__: Any) -> None:
        raise AssertionError("a database connection was opened")

    monkeypatch.setattr("peyto.api.deps.psycopg.connect", boom)
    headers = {"X-API-Key": key} if key else {}
    assert client.get("/v1/plugins", headers=headers).status_code == 401


def test_well_formed_key_with_database_down_is_503(client: TestClient) -> None:
    response = client.get("/v1/plugins", headers={"X-API-Key": GOOD_SHAPE_KEY})
    assert response.status_code == 503


def test_declared_oversized_body_is_413(client: TestClient) -> None:
    response = client.post("/v1/specs", content="a" * (LIMIT + 1))
    assert response.status_code == 413


def test_streamed_oversized_body_is_413_once_the_app_reads_it() -> None:
    async def echo(request: Request) -> Response:
        return Response(str(len(await request.body())))

    app = Starlette(routes=[Route("/", echo, methods=["POST"])])
    app.add_middleware(BodyLimitMiddleware, max_bytes=LIMIT)

    def chunks(n: int) -> Iterator[bytes]:
        for _ in range(n):
            yield b"a" * 100

    with TestClient(app) as c:  # a generator body is sent chunked, without Content-Length
        assert c.post("/", content=chunks(LIMIT // 100 + 2)).status_code == 413
        assert c.post("/", content=chunks(3)).text == "300"


def test_body_at_the_limit_is_not_rejected_as_too_large(client: TestClient) -> None:
    response = client.post("/v1/specs", content="a" * LIMIT)
    assert response.status_code == 401  # reached auth


def test_body_limit_defaults_to_one_mebibyte_and_reads_the_environment() -> None:
    base = {"PEYTO_API_DSN": "postgresql://x/db"}
    assert ApiSettings.from_env(base).max_body_bytes == DEFAULT_MAX_BODY_BYTES == 1024 * 1024
    assert ApiSettings.from_env({**base, "PEYTO_API_MAX_BODY_BYTES": "5000"}).max_body_bytes == 5000
    for bad in ("0", "-1", "lots"):
        with pytest.raises(ValueError, match="PEYTO_API_MAX_BODY_BYTES"):
            ApiSettings.from_env({**base, "PEYTO_API_MAX_BODY_BYTES": bad})


def test_readyz_does_not_leak_connection_details(client: TestClient) -> None:
    response = client.get("/readyz")
    assert response.status_code == 503
    assert "postgres unreachable" in response.json()["reasons"]
    assert "127.0.0.1" not in response.text and "nobody" not in response.text


@pytest.mark.parametrize(
    ("docs", "status"), [(True, 200), (False, 404)], ids=["docs-on", "docs-off"]
)
def test_the_schema_and_docs_pages_follow_the_docs_setting(
    tmp_path: Path, docs: bool, status: int
) -> None:
    settings = ApiSettings(dsn=UNREACHABLE_DSN, docs=docs)
    app = create_app(settings, registry=FilesystemRegistry(str(tmp_path)))
    with TestClient(app) as c:
        for path in ("/openapi.json", "/docs", "/redoc"):
            assert c.get(path).status_code == status


def test_docs_setting_reads_the_environment_and_defaults_to_on() -> None:
    base = {"PEYTO_API_DSN": "postgresql://x/db"}
    assert ApiSettings.from_env(base).docs is True
    assert ApiSettings.from_env({**base, "PEYTO_API_DOCS": "off"}).docs is False
    assert ApiSettings.from_env({**base, "PEYTO_API_DOCS": " ON "}).docs is True
    with pytest.raises(ValueError, match="PEYTO_API_DOCS"):
        ApiSettings.from_env({**base, "PEYTO_API_DOCS": "maybe"})


def test_chunked_oversized_body_on_a_pydantic_route_is_413_not_400() -> None:
    app = FastAPI()
    app.add_middleware(BodyLimitMiddleware, max_bytes=LIMIT)

    @app.post("/items")
    def create(item: Item) -> str:
        return item.name

    def chunks() -> Iterator[bytes]:
        yield b'{"name": "'
        for _ in range(LIMIT // 100 + 2):
            yield b"a" * 100
        yield b'"}'

    with TestClient(app) as c:
        assert (
            c.post(
                "/items", content=chunks(), headers={"content-type": "application/json"}
            ).status_code
            == 413
        )
        assert c.post("/items", json={"name": "ok"}).status_code == 200


def test_a_413_carries_the_instance_header(client: TestClient) -> None:
    response = client.post("/v1/specs", content="a" * (LIMIT + 1))
    assert response.status_code == 413
    assert "x-peyto-instance" in response.headers


def test_openapi_declares_the_api_key_header_so_docs_can_authorize(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()

    schemes = spec["components"]["securitySchemes"]
    assert {"type": "apiKey", "in": "header", "name": "X-API-Key"}.items() <= next(
        iter(schemes.values())
    ).items()
    assert spec["paths"]["/v1/plugins"]["get"]["security"]
