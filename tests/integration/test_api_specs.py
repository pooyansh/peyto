"""Spec routes: validate vs register, reads, time previews and schedules."""

from __future__ import annotations

import copy
from datetime import date, timedelta
from typing import Any
from uuid import uuid4

import psycopg
import pytest
import yaml
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings  # noqa: F401

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
CAL = "apical"
YAML_HEADERS = {"Content-Type": "application/yaml"}


@pytest.fixture(autouse=True)
def calendar(db: Db) -> None:
    start = date(2026, 1, 1)
    days = [start + timedelta(days=i) for i in range(900)]
    db["super"].cursor().executemany(
        "INSERT INTO core.calendars (name, day) VALUES (%s, %s) ON CONFLICT DO NOTHING",
        [(CAL, d) for d in days if d.weekday() < 5],
    )


@pytest.fixture
def name() -> str:
    return f"s_{uuid4().hex[:10]}"


def _spec(name: str, grid: dict[str, Any] | None = None, **time: Any) -> dict[str, Any]:
    return {
        "metadata": {"name": name, "owner": "ds-team"},
        "data": {
            "series_keys": ["entity_id"],
            "target": {"feature_view": "target_daily", "column": "y"},
            "features": {
                "feast_project": "forecasting",
                "feature_service": "forecast_daily_v1",
                "history": {"feature_view": "target_recent", "column": "y_window"},
                "history_window": 400,
            },
        },
        "time": {
            "timezone": "America/Toronto",
            "grid": grid or {"kind": "calendar", "calendar": CAL},
            "data_lag": "6h",
            "runs": [{"name": "daily", "on": "period", "steps": ["predict"]}],
            **time,
        },
        "model": {
            "plugin": "seasonal_naive",
            "plugin_version": ">=0.1,<1",
            "params": {"season_length": 5},
            "quantiles": [0.1, 0.5, 0.9],
        },
        "horizon": {"steps": 10, "gap": 0},
        "backtest": {
            "strategy": "expanding",
            "n_origins": 6,
            "step": 5,
            "metrics": ["wape"],
        },
        "monitoring": {"actuals": {"feature_service": "labels_daily_v1"}},
    }


def _count_specs(db: Db, name: str) -> int:
    row = db["super"].execute("SELECT count(*) FROM core.specs WHERE name = %s", (name,)).fetchone()
    assert row is not None
    return int(row[0])


def test_validate_has_no_side_effects(api_client: ApiClientFactory, db: Db, name: str) -> None:
    resp = api_client(("modeler",)).post("/v1/specs:validate", json=_spec(name))
    assert resp.status_code == 200
    assert resp.json() == {"valid": True, "errors": [], "warnings": []}
    assert _count_specs(db, name) == 0


def test_validate_reports_layer_and_path_without_422(
    api_client: ApiClientFactory, name: str
) -> None:
    body = _spec(name)
    body["model"]["plugin"] = "nope"
    body["horizon"]["steps"] = 0  # structural
    resp = api_client(("modeler",)).post("/v1/specs:validate", json=body)
    assert resp.status_code == 200
    out = resp.json()
    assert out["valid"] is False
    assert {k: out["errors"][0][k] for k in ("layer", "path")} == {
        "layer": 1,
        "path": "horizon.steps",
    }
    body["horizon"]["steps"] = 3
    out = api_client(("modeler",)).post("/v1/specs:validate", json=body).json()
    assert [(e["layer"], e["path"]) for e in out["errors"]] == [(2, "model.plugin")]


def test_register_then_identical_is_200_same_version_then_edit_is_v2(
    api_client: ApiClientFactory, name: str
) -> None:
    client = api_client(("modeler",), principal="alice")
    first = client.post("/v1/specs", json=_spec(name))
    assert first.status_code == 201
    assert (first.json()["name"], first.json()["version"], first.json()["created"]) == (
        name,
        1,
        True,
    )
    again = client.post("/v1/specs", json=_spec(name))
    assert again.status_code == 200
    assert again.json() == first.json() | {"created": False}
    edited = _spec(name)
    edited["horizon"]["steps"] = 12
    second = client.post("/v1/specs", json=edited)
    assert second.status_code == 201
    assert second.json()["version"] == 2
    assert second.json()["content_hash"] != first.json()["content_hash"]


def test_register_invalid_is_422_with_errors_and_writes_nothing(
    api_client: ApiClientFactory, db: Db, name: str
) -> None:
    body = _spec(name)
    body["model"]["params"] = {"season_length": "x"}
    resp = api_client(("modeler",)).post("/v1/specs", json=body)
    assert resp.status_code == 422
    errors = resp.json()["errors"]
    assert errors[0]["layer"] == 2 and errors[0]["path"] == "model.params"
    assert _count_specs(db, name) == 0


def test_register_structurally_invalid_is_422(api_client: ApiClientFactory, name: str) -> None:
    body = _spec(name)
    body["bogus"] = 1
    resp = api_client(("modeler",)).post("/v1/specs", json=body)
    assert resp.status_code == 422
    assert resp.json()["errors"][0]["path"] == "bogus"


def test_yaml_body_is_accepted_including_bare_on_key(
    api_client: ApiClientFactory, name: str
) -> None:
    text = yaml.safe_dump(_spec(name)).replace("'on': period", "on: period")
    assert "on: period" in text
    client = api_client(("modeler",))
    assert client.post("/v1/specs:validate", content=text, headers=YAML_HEADERS).json()["valid"]
    resp = client.post("/v1/specs", content=text, headers=YAML_HEADERS)
    assert resp.status_code == 201


def test_malformed_body_is_422(api_client: ApiClientFactory) -> None:
    client = api_client(("modeler",))
    assert (
        client.post(
            "/v1/specs", content="{nope", headers={"Content-Type": "application/json"}
        ).status_code
        == 422
    )
    assert client.post("/v1/specs", content="- a\n- b\n", headers=YAML_HEADERS).status_code == 422


def test_roles_viewer_cannot_register_or_validate_and_anonymous_is_401(
    api_client: ApiClientFactory, name: str
) -> None:
    viewer = api_client(("viewer",))
    assert viewer.post("/v1/specs", json=_spec(name)).status_code == 403
    assert viewer.post("/v1/specs:validate", json=_spec(name)).status_code == 403
    assert api_client(None).post("/v1/specs", json=_spec(name)).status_code == 401
    assert api_client(None).get("/v1/schedules").status_code == 401


def test_reads_latest_version_and_paging(api_client: ApiClientFactory, name: str) -> None:
    modeler = api_client(("modeler",), principal="alice")
    modeler.post("/v1/specs", json=_spec(name))
    edited = _spec(name)
    edited["horizon"]["steps"] = 12
    modeler.post("/v1/specs", json=edited)
    viewer = api_client(("viewer",))
    latest = viewer.get(f"/v1/specs/{name}").json()
    assert latest["version"] == 2 and latest["submitted_by"] == "alice"
    assert latest["content"]["horizon"]["steps"] == 12
    v1 = viewer.get(f"/v1/specs/{name}/versions/1").json()
    assert v1["content"]["horizon"]["steps"] == 10
    assert viewer.get(f"/v1/specs/{name}/versions/9").status_code == 404
    assert viewer.get("/v1/specs/missing_one").status_code == 404

    page = viewer.get("/v1/specs", params={"limit": 1}).json()
    seen = [i["name"] for i in page["items"]]
    while page["next_cursor"]:
        page = viewer.get("/v1/specs", params={"limit": 1, "cursor": page["next_cursor"]}).json()
        seen += [i["name"] for i in page["items"]]
    assert name in seen and seen == sorted(seen)


def test_origins_of_a_calendar_spec_skip_weekends(api_client: ApiClientFactory, name: str) -> None:
    api_client(("modeler",)).post("/v1/specs", json=_spec(name))
    resp = api_client().get(
        f"/v1/specs/{name}/origins",
        params={"start": "2026-12-07T00:00:00Z", "end": "2026-12-21T00:00:00Z"},
    )
    assert resp.status_code == 200
    starts = resp.json()["items"]
    assert len(starts) == 10  # two Mon-Fri weeks
    assert starts[0] == "2026-12-07T14:30:00Z" or starts[0].startswith("2026-12-07")
    assert resp.json()["next_cursor"] is None


def test_origins_of_a_ten_minute_spec_are_capped_with_cursor(
    api_client: ApiClientFactory, name: str
) -> None:
    api_client(("modeler",)).post("/v1/specs", json=_spec(name, {"kind": "fixed", "every": "10m"}))
    client = api_client()
    params = {"start": "2026-12-07T00:00:00Z", "end": "2026-12-08T00:00:00Z"}
    small = client.get(f"/v1/specs/{name}/origins", params=params).json()
    assert len(small["items"]) == 144 and small["next_cursor"] is None
    params["end"] = "2026-12-20T00:00:00Z"
    page = client.get(f"/v1/specs/{name}/origins", params=params).json()
    assert len(page["items"]) == 1000
    assert page["next_cursor"] == "2026-12-13T22:40:00+00:00"
    nxt = client.get(
        f"/v1/specs/{name}/origins", params={**params, "cursor": page["next_cursor"]}
    ).json()
    assert nxt["items"][0].startswith("2026-12-13T22:40:00")


@pytest.mark.parametrize(
    "params",
    [
        {"start": "2026-12-07T00:00:00", "end": "2026-12-08T00:00:00Z"},
        {"start": "2026-12-08T00:00:00Z", "end": "2026-12-07T00:00:00Z"},
        {"start": "2025-01-01T00:00:00Z", "end": "2027-12-07T00:00:00Z"},
    ],
)
def test_origins_bad_windows_are_422(
    api_client: ApiClientFactory, name: str, params: dict[str, str]
) -> None:
    api_client(("modeler",)).post("/v1/specs", json=_spec(name))
    assert api_client().get(f"/v1/specs/{name}/origins", params=params).status_code == 422


def test_run_times_for_period_and_cron_rules(api_client: ApiClientFactory, name: str) -> None:
    runs = [
        {"name": "daily", "on": "period", "steps": ["predict"]},
        {"name": "evaluate", "cron": "0 20 * * 1-5", "steps": ["evaluate"]},
    ]
    api_client(("modeler",)).post("/v1/specs", json=_spec(name, runs=runs))
    resp = api_client().get(
        f"/v1/specs/{name}/run_times",
        params={"start": "2026-12-07T00:00:00Z", "end": "2026-12-12T00:00:00Z"},
    )
    assert resp.status_code == 200
    by_name = {r["name"]: r for r in resp.json()}
    assert by_name["daily"]["kind"] == "period" and len(by_name["daily"]["times"]) == 4
    assert by_name["evaluate"]["kind"] == "cron"
    # 20:00 Toronto in December = 01:00Z next day: Tue..Sat 01:00Z (the Mon 7th 20:00 -> 8th)
    assert by_name["evaluate"]["times"][0] == "2026-12-08T01:00:00Z"
    assert len(by_name["evaluate"]["times"]) == 4


def test_run_times_across_a_toronto_dst_transition(api_client: ApiClientFactory, name: str) -> None:
    runs = [{"name": "morning", "cron": "30 9 * * *", "steps": ["predict"]}]
    api_client(("modeler",)).post("/v1/specs", json=_spec(name, runs=runs))
    resp = api_client().get(
        f"/v1/specs/{name}/run_times",
        params={"start": "2027-03-13T00:00:00Z", "end": "2027-03-16T00:00:00Z"},
    )
    times = resp.json()[0]["times"]
    # DST began 2027-03-14: 09:30 local is 14:30Z before, 13:30Z after.
    assert times == ["2027-03-13T14:30:00Z", "2027-03-14T13:30:00Z", "2027-03-15T13:30:00Z"]


def test_run_times_window_is_capped_at_31_days(api_client: ApiClientFactory, name: str) -> None:
    api_client(("modeler",)).post("/v1/specs", json=_spec(name))
    resp = api_client().get(
        f"/v1/specs/{name}/run_times",
        params={"start": "2026-12-01T00:00:00Z", "end": "2027-02-01T00:00:00Z"},
    )
    assert resp.status_code == 422


def test_schedules_shape_ticks_and_retrain_cron_rules(
    api_client: ApiClientFactory, name: str
) -> None:
    runs = [
        {"name": "daily", "on": "period", "steps": ["materialize", "predict"]},
        {"name": "evaluate", "cron": "0 20 * * 1-5", "steps": ["evaluate"]},
    ]
    body = _spec(name, runs=runs)
    body["retrain"] = [
        {
            "name": "refresh",
            "strategy": "incremental",
            "cron": "0 2 * * *",
            "budget": {"epochs": 3},
        },
        {"name": "on_decay", "strategy": "full", "on": {"skill_below": 0.0, "for_origins": 3}},
    ]
    modeler = api_client(("modeler",))
    validated = modeler.post("/v1/specs:validate", json=body).json()
    assert validated["valid"] is True
    assert [w["path"] for w in validated["warnings"]] == ["retrain[0].strategy"]
    assert validated["warnings"][0]["message"] == (
        "plugin seasonal_naive supports only full retraining; "
        "rule 'refresh' will run as a full retrain"
    )
    assert modeler.post("/v1/specs", json=body).status_code == 201

    answer = api_client().get("/v1/schedules", params={"spec": name}).json()
    entries = answer["schedules"]
    assert {e["spec"] for e in entries} == {name}  # ?spec= filters
    by_name = {e["name"]: e for e in entries}
    assert set(by_name) == {"daily", "evaluate", "refresh"}  # decay trigger is not scheduled
    assert by_name["daily"] == {
        "spec": name,
        "name": "daily",
        "cron": "* * * * *",
        "timezone": "UTC",
        "steps": ["materialize", "predict"],
        "tick": True,
        "kind": "run",
        "grid": {"kind": "calendar", "calendar": CAL},
        "grid_timezone": "America/Toronto",
        "data_lag": "6h",
        "retrain": None,
    }
    assert answer["calendars"][CAL][:3] == ["2026-01-01", "2026-01-02", "2026-01-05"]
    assert by_name["evaluate"]["cron"] == "0 20 * * 1-5"
    assert by_name["evaluate"]["timezone"] == "America/Toronto"
    assert by_name["evaluate"]["tick"] is False
    assert (by_name["refresh"]["kind"], by_name["refresh"]["cron"]) == ("retrain", "0 2 * * *")
    assert by_name["refresh"]["tick"] is False
    assert by_name["refresh"]["retrain"] == {
        "rule": "refresh",
        "strategy": "incremental",
        "promotion": "auto",
        "budget": {"epochs": 3},
        "replay": None,
        "window": None,
    }
    assert by_name["refresh"]["data_lag"] == "6h"


def test_schedule_entries_of_a_fixed_grid_carry_no_calendars(
    api_client: ApiClientFactory, name: str
) -> None:
    body = _spec(name, {"kind": "fixed", "every": "10m"})
    api_client(("modeler",)).post("/v1/specs", json=body)
    answer = api_client().get("/v1/schedules", params={"spec": name}).json()
    [entry] = answer["schedules"]
    assert entry["grid"] == {"kind": "fixed", "every": "10m"}
    assert answer["calendars"] == {}


def test_schedules_have_an_etag_and_answer_304_while_nothing_changed(
    api_client: ApiClientFactory, name: str
) -> None:
    modeler = api_client(("modeler",))
    modeler.post("/v1/specs", json=_spec(name, {"kind": "fixed", "every": "10m"}))
    viewer = api_client()
    first = viewer.get("/v1/schedules", params={"spec": name})
    etag = first.headers["etag"]
    same = viewer.get("/v1/schedules", params={"spec": name}, headers={"If-None-Match": etag})
    assert (same.status_code, same.content) == (304, b"")
    changed = _spec(name, {"kind": "fixed", "every": "5m"})
    assert modeler.post("/v1/specs", json=changed).status_code == 201
    again = viewer.get("/v1/schedules", params={"spec": name}, headers={"If-None-Match": etag})
    assert again.status_code == 200 and again.headers["etag"] != etag


def test_register_keeps_warnings_out_of_the_way(api_client: ApiClientFactory, name: str) -> None:
    body = copy.deepcopy(_spec(name))
    body["retrain"] = [{"name": "refresh", "strategy": "incremental", "cron": "0 2 * * *"}]
    assert api_client(("modeler",)).post("/v1/specs", json=body).status_code == 201


def test_invalid_retrain_cron_is_rejected(api_client: ApiClientFactory, name: str) -> None:
    body = _spec(name)
    body["retrain"] = [{"name": "r", "strategy": "full", "cron": "0 2 * *"}]
    resp = api_client(("modeler",)).post("/v1/specs", json=body)
    assert resp.status_code == 422
    assert resp.json()["errors"][0]["path"] == "retrain[0].cron"


def test_fixed_grid_registration_reports_created_then_not(
    api_client: ApiClientFactory, name: str
) -> None:
    client = api_client(("modeler",), principal="alice")
    body = _spec(name, {"kind": "fixed", "every": "10m"})
    first = client.post("/v1/specs", json=body)
    assert (first.status_code, first.json()["created"]) == (201, True)
    again = client.post("/v1/specs", json=body)
    assert (again.status_code, again.json()["created"]) == (200, False)


def test_origins_cursor_without_timezone_is_422(api_client: ApiClientFactory, name: str) -> None:
    client = api_client(("modeler",))
    assert client.post("/v1/specs", json=_spec(name)).status_code == 201
    r = client.get(
        f"/v1/specs/{name}/origins",
        params={
            "start": "2026-03-02T00:00:00Z",
            "end": "2026-03-09T00:00:00Z",
            "cursor": "2026-03-03T00:00:00",
        },
    )
    assert r.status_code == 422


def test_cron_with_non_ascii_digit_is_a_validation_issue(
    api_client: ApiClientFactory, name: str
) -> None:
    body = _spec(name)
    body["retrain"] = [{"name": "r", "strategy": "full", "cron": "0 \u00b2 * * *"}]
    resp = api_client(("modeler",)).post("/v1/specs", json=body)
    assert resp.status_code == 422
    assert resp.json()["errors"][0]["path"] == "retrain[0].cron"


IMAGE_REF = f"registry.example.com/peyto/models@sha256:{'c' * 64}"


@pytest.fixture
def image_row(db: Db) -> Any:
    """An active catalog row for a plugin that is not installed in the platform image."""
    db["super"].execute("DELETE FROM core.model_images")
    caps = (
        '{"requires_fit": true, "global_model": true, "past_covariates": false,'
        ' "future_covariates": false, "static_covariates": false, "output": "quantile"}'
    )
    schema = '{"type": "object", "properties": {"depth": {"type": "integer"}}}'
    db["super"].execute(
        "INSERT INTO core.model_images (ref, repository, lock_hash, plugin, plugin_version,"
        " capabilities, params_schema, contract, python, peyto_version, conformance,"
        " requirements, created_by) VALUES (%s, 'peyto/models', 'l', 'catalog_only', '1.0.0',"
        " %s, %s, '1.0', '3.12', '0.1', 'passed', '{}', 'tester')",
        (IMAGE_REF, caps, schema),
    )
    yield
    db["super"].execute("DELETE FROM core.model_images")


def _image_spec(name: str) -> dict[str, Any]:
    body = _spec(name)
    body["model"] = {
        "plugin": "catalog_only",
        "plugin_version": ">=1,<2",
        "params": {"depth": 3},
        "quantiles": [0.1, 0.5, 0.9],
    }
    return body


def test_a_plugin_that_lives_only_in_a_model_image_validates_and_registers(
    api_client: ApiClientFactory, image_row: None, name: str
) -> None:
    client = api_client(("modeler",))
    assert client.post("/v1/specs:validate", json=_image_spec(name)).json()["valid"] is True
    assert client.post("/v1/specs", json=_image_spec(name)).status_code == 201


def test_a_plugin_unknown_to_installs_and_catalog_is_still_refused(
    api_client: ApiClientFactory, db: Db, name: str
) -> None:
    db["super"].execute("DELETE FROM core.model_images")
    resp = api_client(("modeler",)).post("/v1/specs", json=_image_spec(name))
    assert resp.status_code == 422


def test_image_pin_and_compute_profile_are_checked_at_registration(
    api_client: ApiClientFactory, image_row: None, name: str
) -> None:
    client = api_client(("modeler",))
    pinned = _image_spec(name)
    pinned["model"]["image"] = IMAGE_REF
    assert client.post("/v1/specs", json=pinned).status_code == 201
    pinned["model"]["image"] = IMAGE_REF.replace("c" * 64, "d" * 64)
    assert client.post("/v1/specs", json=pinned).status_code == 422
    unknown_profile = _image_spec(name)
    unknown_profile["model"]["compute"] = "gpu-xl"
    resp = client.post("/v1/specs:validate", json=unknown_profile)
    assert [e["path"] for e in resp.json()["errors"]] == ["model.compute"]
