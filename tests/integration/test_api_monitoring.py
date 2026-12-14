"""GET /v1/monitoring/{spec}/accuracy: by horizon, origin and model version, any role."""

from __future__ import annotations

import json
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


def _pages(client: Any, spec: str, path: str, key: str, **params: Any) -> list[Any]:
    """Follow next_cursor to the end, with page size 1; the items in order."""
    out: list[Any] = []
    cursor: str | None = None
    for _ in range(20):
        query = {**params, "limit": 1, **({} if cursor is None else {"cursor": cursor})}
        body = client.get(f"/v1/monitoring/{spec}/{path}", params=query).json()
        assert len(body[key]) <= 1
        out += body[key]
        cursor = body["next_cursor"]
        if cursor is None:
            return out
    raise AssertionError("cursor never ended")


@pytest.mark.parametrize("by,expected", [("h", 3), ("origin", 2), ("model_version", 2)])
def test_accuracy_pages_cover_every_row_once(
    api_client: ApiClientFactory, scored: str, by: str, expected: int
) -> None:
    client = api_client()
    whole = _get(client, scored, by=by).json()
    assert whole["next_cursor"] is None and len(whole["rows"]) == expected
    assert _pages(client, scored, "accuracy", "rows", by=by) == whole["rows"]


def test_accuracy_bad_cursor_is_422(api_client: ApiClientFactory, scored: str) -> None:
    assert _get(api_client(), scored, cursor="garbage").status_code == 422
    assert _get(api_client(), scored, limit=0).status_code == 422


def _check(db: Db, spec: str, name: str, as_of: Any, key: str = "") -> None:
    db["super"].execute(
        "INSERT INTO monitoring.data_checks (spec, check_name, key, value, as_of, details)"
        " VALUES (%s, %s, %s, 1.5, %s, '{\"k\": 1}')",
        (spec, name, key, as_of),
    )


def test_checks_newest_first_paged_and_filtered(api_client: ApiClientFactory, db: Db) -> None:
    spec = new_spec(db)
    other = new_spec(db)
    for i, name in enumerate(["freshness", "row_count", "freshness"]):
        _check(db, spec, name, AT + timedelta(hours=i))
    _check(db, other, "freshness", AT)
    client = api_client()
    items = _pages(client, spec, "checks", "items")
    assert [i["check_name"] for i in items] == ["freshness", "row_count", "freshness"]
    assert items[0]["as_of"] > items[2]["as_of"] or items[0]["id"] > items[2]["id"]
    assert {i["spec"] for i in items} == {spec} and items[0]["details"] == {"k": 1}
    only = client.get(f"/v1/monitoring/{spec}/checks", params={"check": "row_count"}).json()
    assert [i["check_name"] for i in only["items"]] == ["row_count"]
    assert client.get(f"/v1/monitoring/{spec}/checks", params={"cursor": "x"}).status_code == 422
    assert client.get("/v1/monitoring/nope/checks").status_code == 404
    assert api_client(roles=None).get(f"/v1/monitoring/{spec}/checks").status_code == 401


def _alert(
    db: Db, rule: str, key: str, first_seen: Any, state: str = "open", spec: str | None = None
) -> None:
    resolved = first_seen + timedelta(minutes=5) if state == "resolved" else None
    details = json.dumps({"spec": spec} if spec is not None else {})
    db["super"].execute(
        "INSERT INTO monitoring.alerts"
        " (rule, key, state, first_seen, last_seen, resolved_at, details)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s)",
        (rule, key, state, first_seen, first_seen, resolved, details),
    )


def test_alerts_of_the_spec_newest_first_paged_and_filtered(
    api_client: ApiClientFactory, db: Db
) -> None:
    db["super"].execute("TRUNCATE monitoring.alerts")
    spec = new_spec(db)
    _alert(db, "job_failed", f"{spec}/predict", AT, "resolved", spec)
    _alert(db, "deadline_missed", spec, AT + timedelta(hours=1), spec=spec)
    _alert(db, "job_failed", f"{spec}/train", AT + timedelta(hours=2), spec=spec)
    _alert(db, "job_failed", "someone_else/predict", AT + timedelta(hours=3), spec="other")
    _alert(db, "heartbeat_age_s", f"{spec}x/predict", AT + timedelta(hours=4))
    client = api_client()
    items = _pages(client, spec, "alerts", "items")
    assert [i["key"] for i in items] == [f"{spec}/train", spec, f"{spec}/predict"]
    resolved = client.get(f"/v1/monitoring/{spec}/alerts", params={"state": "resolved"}).json()
    assert [i["key"] for i in resolved["items"]] == [f"{spec}/predict"]
    assert resolved["items"][0]["resolved_at"] is not None
    assert client.get(f"/v1/monitoring/{spec}/alerts", params={"state": "x"}).status_code == 422
    assert client.get(f"/v1/monitoring/{spec}/alerts", params={"cursor": "x"}).status_code == 422
    assert client.get("/v1/monitoring/nope/alerts").status_code == 404
    assert api_client(roles=None).get(f"/v1/monitoring/{spec}/alerts").status_code == 401


def test_cross_spec_alerts_are_not_listed_under_a_spec_named_like_their_key(
    api_client: ApiClientFactory, db: Db
) -> None:
    db["super"].execute("TRUNCATE monitoring.alerts")
    spec = "inference"  # the name of a queue, so a key-based scope would leak its alerts
    api_dsn_spec = new_spec(db, name=spec)
    assert api_dsn_spec == spec
    own = new_spec(db)
    _alert(db, "queue_oldest_pending_s", "inference", AT)  # a queue, no owning spec
    _alert(db, "job_durations", "inference/predict", AT)
    _alert(db, "heartbeat_age_s", "running", AT)
    _alert(db, "job_failed", "inference/predict", AT + timedelta(hours=1), spec=spec)
    _alert(db, "job_failed", f"{own}/predict", AT, spec=own)
    items = api_client().get(f"/v1/monitoring/{spec}/alerts").json()["items"]
    assert [i["key"] for i in items] == ["inference/predict"]
    assert [i["rule"] for i in items] == ["job_failed"]
