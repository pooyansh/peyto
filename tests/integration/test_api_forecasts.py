"""GET /v1/forecasts: published rows, keyset paging, quantile-agnostic columns, 404."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings  # noqa: F401
from api_job_support import AT, new_spec

from peyto.api._specs_access import encode_cursor

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
ORIGIN = AT  # inside the partition window created at registration
SERIES = ("a", "b", "c")
HORIZON = 4


@pytest.fixture
def published(db: Db) -> str:
    spec = new_spec(db)
    job = uuid4()
    sup = db["super"]
    for series in SERIES:
        for h in range(1, HORIZON + 1):
            sup.execute(
                "INSERT INTO forecast.forecasts"
                " (spec, origin, job_id, attempt, model_version, series_id, ds, h,"
                "  yhat, q10, q50, q90) VALUES (%s, %s, %s, 1, 2, %s, %s, %s, 5, 4, 5, 6)",
                (spec, ORIGIN, job, series, ORIGIN + timedelta(minutes=10 * h), h),
            )
    sup.execute(
        "INSERT INTO forecast.published (spec, origin, job_id, attempt, model_version, n_rows)"
        " VALUES (%s, %s, %s, 1, 2, %s)",
        (spec, ORIGIN, job, len(SERIES) * HORIZON),
    )
    return spec


def _get(client: Any, spec: str, **params: Any) -> Any:
    return client.get(
        "/v1/forecasts", params={"spec": spec, "origin": ORIGIN.isoformat(), **params}
    )


def test_rows_page_in_series_and_horizon_order(
    api_client: ApiClientFactory, published: str
) -> None:
    viewer = api_client()
    seen: list[tuple[str, int]] = []
    cursor: str | None = None
    pages = 0
    while True:
        body = _get(viewer, published, limit=5, **({"cursor": cursor} if cursor else {})).json()
        pages += 1
        seen += [(r["series_id"], r["h"]) for r in body["items"]]
        cursor = body["next_cursor"]
        if cursor is None:
            break
    assert pages == 3
    assert seen == [(s, h) for s in SERIES for h in range(1, HORIZON + 1)]


def test_header_describes_the_publication(api_client: ApiClientFactory, published: str) -> None:
    body = _get(api_client(), published, limit=1).json()
    assert (body["spec"], body["model_version"], body["n_rows"]) == (published, 2, 12)
    assert datetime.fromisoformat(body["origin"]) == ORIGIN


def test_rows_return_stored_columns_as_is(api_client: ApiClientFactory, published: str) -> None:
    row = _get(api_client(), published, limit=1).json()["items"][0]
    assert {"series_id", "ds", "h", "yhat", "q10", "q50", "q90", "model_version"} <= set(row)
    assert (row["yhat"], row["q10"], row["q90"]) == (5, 4, 6)


def test_series_filter(api_client: ApiClientFactory, published: str) -> None:
    body = _get(api_client(), published, series_id="b").json()
    assert {r["series_id"] for r in body["items"]} == {"b"}
    assert len(body["items"]) == HORIZON and body["next_cursor"] is None


def test_unpublished_origin_or_spec_is_404(api_client: ApiClientFactory, published: str) -> None:
    viewer = api_client()
    other = (ORIGIN + timedelta(minutes=10)).isoformat()
    assert (
        viewer.get("/v1/forecasts", params={"spec": published, "origin": other}).status_code == 404
    )
    assert _get(viewer, "nope").status_code == 404


def test_validation_and_auth(api_client: ApiClientFactory, published: str) -> None:
    viewer = api_client()
    assert viewer.get("/v1/forecasts", params={"spec": published}).status_code == 422
    assert (
        viewer.get(
            "/v1/forecasts", params={"spec": published, "origin": "2026-12-08T12:00:00"}
        ).status_code
        == 422
    )
    assert _get(viewer, published, limit=0).status_code == 422
    assert _get(viewer, published, cursor="@@").status_code == 422
    assert _get(api_client(roles=None), published).status_code == 401


@pytest.mark.parametrize("parts", [[1, 2], ["a", "b"], ["a", True], ["a", None]])
def test_tampered_forecast_cursor_is_422(
    api_client: ApiClientFactory, published: str, parts: list[Any]
) -> None:
    assert _get(api_client(), published, cursor=encode_cursor(*parts)).status_code == 422
