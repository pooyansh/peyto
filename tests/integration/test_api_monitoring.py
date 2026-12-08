"""GET /v1/monitoring/{spec}/accuracy: by horizon, origin and model version, any role."""

from __future__ import annotations

from datetime import timedelta
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings  # noqa: F401
from api_job_support import AT, new_spec

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
ORIGIN_1 = AT
ORIGIN_2 = AT + timedelta(hours=1)
SCORED = AT + timedelta(days=1)


def _row(
    db: Db, spec: str, origin: Any, version: int, series: str, h: int, y: float, yhat: float,
    as_of: Any = SCORED,
) -> None:  # fmt: skip
    db["super"].execute(
        "INSERT INTO monitoring.accuracy"
        " (spec, origin, model_version, series_id, ds, h, y, yhat, abs_err, as_of, job_id)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        (
            spec, origin, version, series, origin + timedelta(minutes=10 * h), h, y, yhat,
            abs(yhat - y), as_of, uuid4(),
        ),
    )  # fmt: skip


@pytest.fixture
def scored(db: Db) -> str:
    spec = new_spec(db)
    db["super"].execute("TRUNCATE monitoring.accuracy")
    # origin 1 is model v1: h=1 errors 1 and 3 (over), h=2 error -2 (under)
    _row(db, spec, ORIGIN_1, 1, "a", 1, 10.0, 11.0)
    _row(db, spec, ORIGIN_1, 1, "b", 1, 10.0, 13.0)
    _row(db, spec, ORIGIN_1, 1, "a", 2, 10.0, 8.0)
    # origin 2 is model v2: one cell, scored twice (a correction): the latest as_of counts
    _row(db, spec, ORIGIN_2, 2, "a", 1, 20.0, 99.0)
    _row(db, spec, ORIGIN_2, 2, "a", 1, 20.0, 22.0, as_of=SCORED + timedelta(hours=1))
    return spec


def _get(client: Any, spec: str, **params: Any) -> Any:
    return client.get(f"/v1/monitoring/{spec}/accuracy", params=params)


def test_default_groups_by_horizon(api_client: ApiClientFactory, scored: str) -> None:
    got = _get(api_client(), scored)
    assert got.status_code == 200, got.text
    body = got.json()
    assert (body["spec"], body["by"]) == (scored, "h")
    by_key = {(r["model_version"], r["h"]): r for r in body["rows"]}
    assert set(by_key) == {(1, 1), (1, 2), (2, 1)}
    h1 = by_key[(1, 1)]
    assert h1["n"] == 2 and h1["origin"] is None
    assert h1["mae"] == pytest.approx(2.0)
    assert h1["bias"] == pytest.approx(2.0)  # mean(yhat - y) = (1 + 3) / 2
    assert h1["wape"] == pytest.approx(4 / 20)
    assert by_key[(1, 2)]["bias"] == pytest.approx(-2.0)
    corrected = by_key[(2, 1)]
    assert corrected["n"] == 1 and corrected["mae"] == pytest.approx(2.0)  # 22 vs 20, not 99


def test_by_origin(api_client: ApiClientFactory, scored: str) -> None:
    rows = _get(api_client(), scored, by="origin").json()["rows"]
    assert [(r["model_version"], r["n"], r["h"]) for r in rows] == [(1, 3, None), (2, 1, None)]
    assert rows[0]["origin"].startswith(ORIGIN_1.strftime("%Y-%m-%dT%H:%M:%S"))
    assert rows[0]["mae"] == pytest.approx((1 + 3 + 2) / 3)


def test_by_model_version(api_client: ApiClientFactory, scored: str) -> None:
    rows = _get(api_client(), scored, by="model_version").json()["rows"]
    assert [(r["model_version"], r["n"]) for r in rows] == [(1, 3), (2, 1)]
    v1 = rows[0]
    assert (v1["h"], v1["origin"]) == (None, None)
    assert v1["wape"] == pytest.approx(6 / 30)
    assert v1["bias"] == pytest.approx((1 + 3 - 2) / 3)
    assert rows[1]["wape"] == pytest.approx(2 / 20)


def test_any_role_may_read(api_client: ApiClientFactory, scored: str) -> None:
    for role in ("viewer", "modeler", "approver", "service", "admin"):
        assert _get(api_client(roles=(role,)), scored).status_code == 200


def test_spec_without_scored_forecasts_has_no_rows(api_client: ApiClientFactory, db: Db) -> None:
    assert _get(api_client(), new_spec(db)).json()["rows"] == []


def test_unknown_spec_is_404_bad_grouping_is_422_and_no_key_is_401(
    api_client: ApiClientFactory, scored: str
) -> None:
    assert _get(api_client(), "no_such_spec").status_code == 404
    assert _get(api_client(), scored, by="series").status_code == 422
    assert _get(api_client(roles=None), scored).status_code == 401
