"""The serve HTTP contract against fakes (no database, no Feast)."""

from __future__ import annotations

import threading
import time
from datetime import UTC, date, datetime, timedelta
from datetime import time as clock_time
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pytest
from fastapi.testclient import TestClient
from serve_fakes import NAME, ORIGIN, STEP, Env

from peyto.api.deps import Principal
from peyto.features.keys import target_key as _key
from peyto.timegrid import CalendarGrid

URL = "/v1/online/forecast"


@pytest.fixture
def env() -> Env:
    e = Env()
    for sid in ("a", "b", "c", "d"):
        e.store.put(sid, ORIGIN)
    return e


def _post(env: Env, **body: Any) -> Any:
    payload = {"spec": NAME, "series": ["a", "b"], **body}
    return TestClient(env.app).post(URL, json=payload)


def test_forecast_answers_at_the_last_complete_origin_with_the_champion(env: Env) -> None:
    got = _post(env)

    assert got.status_code == 200, got.text
    data = got.json()
    assert data["model_version"] == 1 and data["spec_version"] == 3 and data["stale"] is False
    assert data["origin"] == "2026-12-08T11:50:00Z" and "window_end" not in data
    assert data["as_of"] == "2026-12-08T12:05:00Z"
    rows = data["rows"]
    assert len(rows) == 2 * 4
    assert {r["series_id"] for r in rows} == {"a", "b"}
    assert sorted({r["h"] for r in rows}) == [1, 2, 3, 4]
    assert set(rows[0]["quantiles"]) == {"q10", "q50", "q90"}
    assert rows[0]["ds"] == "2026-12-08T12:00:00Z"
    assert len(env.logged) == 1 and env.logged[0].model_version == 1
    assert env.logged[0].series == ("a", "b")
    assert env.logged[0].response == data  # one serialization: the log holds what was sent


def test_duplicate_series_ids_are_forecast_once(env: Env) -> None:
    assert len(_post(env, series=["a", "a", "b"]).json()["rows"]) == 8


def test_stale_history_is_409_unless_allowed(env: Env) -> None:
    env.now = env.now + 2 * STEP  # the clock moved on, the store did not

    refused = _post(env)
    assert refused.status_code == 409
    assert refused.json()["detail"]["stale"] == ["a", "b"]

    allowed = _post(env, allow_stale=True)
    assert allowed.status_code == 200
    data = allowed.json()
    assert data["stale"] is True and data["origin"] == "2026-12-08T11:50:00Z"
    assert data["rows"][0]["ds"] == "2026-12-08T12:00:00Z"


def test_stale_with_series_at_different_windows_cannot_be_answered(env: Env) -> None:
    env.store.put("b", ORIGIN - STEP)
    env.now = env.now + STEP
    assert _post(env, allow_stale=True).status_code == 409


def test_unknown_series_is_409_even_when_stale_is_allowed(env: Env) -> None:
    got = _post(env, series=["a", "ghost"], allow_stale=True)
    assert got.status_code == 409
    assert "ghost" in got.json()["detail"]["stale"]


def test_too_many_series_is_413(env: Env) -> None:
    got = _post(env, series=["a", "b", "c", "d"])
    assert got.status_code == 413


def test_empty_series_is_422(env: Env) -> None:
    assert _post(env, series=[]).status_code == 422


def test_unknown_spec_is_404(env: Env) -> None:
    assert _post(env, spec="nope").status_code == 404


def test_serving_every_stored_spec_answers_for_a_spec_stored_before_the_refresh() -> None:
    env = Env(all_specs=True)
    env.store.put("a", ORIGIN)
    assert _post(env, series=["a"]).status_code == 200
    assert _post(env, series=["a"], spec="later").status_code == 404
    env.stored.append("later")
    assert _post(env, series=["a"], spec="later").status_code == 404  # until the next refresh
    env.cache.refresh()
    assert _post(env, series=["a"], spec="later").status_code == 200
    assert TestClient(env.app).get("/v1/online/features?spec=later&series_id=a").status_code == 200


def test_model_version_needs_the_modeler_role(env: Env) -> None:
    assert _post(env, model_version=1).status_code == 403
    env.principal = Principal("m", frozenset({"modeler"}))
    assert _post(env, model_version=1).status_code == 200


def test_a_version_that_is_not_loaded_is_409_with_the_allowed_list(env: Env) -> None:
    env.principal = Principal("m", frozenset({"modeler"}))
    got = _post(env, model_version=9)
    assert got.status_code == 409
    assert got.json()["detail"]["allowed"] == [1]


def test_non_empty_overrides_are_422_until_covariates_exist(env: Env) -> None:
    got = _post(env, overrides={"promo": {"2026-12-08T12:00:00Z": 1.0}})
    assert got.status_code == 422
    assert "not supported" in got.json()["detail"]
    assert env.logged == []


def test_empty_overrides_are_accepted_and_not_echoed(env: Env) -> None:
    for empty in ({}, {"promo": {}}, None):
        got = _post(env, overrides=empty)
        assert got.status_code == 200
        assert "overrides" not in got.json()


def test_readyz_needs_a_champion_and_an_answering_store(env: Env) -> None:
    client = TestClient(env.app)
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200

    env.store.down = True
    down = client.get("/readyz")
    assert down.status_code == 503 and down.json()["online_store"] is False
    env.store.down = False


def test_readyz_is_503_before_any_model_is_loaded() -> None:
    env = Env()
    env.cache._snapshot = type(env.cache._snapshot)({})
    assert TestClient(env.app).get("/readyz").status_code == 503


def test_features_returns_the_raw_window(env: Env) -> None:
    client = TestClient(env.app)
    got = client.get("/v1/online/features", params={"spec": NAME, "series_id": "a"})
    assert got.status_code == 200
    data = got.json()
    assert data["window_end"] == "2026-12-08T11:50:00Z" and len(data["y"]) == len(data["ds"]) == 20
    missing = client.get("/v1/online/features", params={"spec": NAME, "series_id": "zz"})
    assert missing.status_code == 404


def test_no_response_mixes_versions_while_the_champion_changes(env: Env) -> None:
    env.registry.aliases["champion"] = 1
    env.cache.refresh()
    stop = threading.Event()
    bad: list[str] = []
    seen: set[int] = set()

    def hammer() -> None:
        client = TestClient(env.app)
        while not stop.is_set():
            body = client.post(URL, json={"spec": NAME, "series": ["a", "b"]}).json()
            versions = {round(r["mean"] / 1000) for r in body["rows"]}
            seen.add(body["model_version"])
            if versions != {body["model_version"]}:
                bad.append(f"{body['model_version']} vs rows from {versions}")

    threads = [threading.Thread(target=hammer) for _ in range(3)]
    for t in threads:
        t.start()
    for version in (2, 1, 2, 3, 2):
        env.registry.aliases["champion"] = version
        env.cache.refresh()
        time.sleep(0.05)
    stop.set()
    for t in threads:
        t.join()

    assert bad == []
    assert 2 in seen


def test_a_window_one_period_past_the_origin_is_answered_at_the_origin(env: Env) -> None:
    for sid in ("a", "b"):
        env.store.put(sid, ORIGIN + STEP)  # rebuilt after the origin period; holds the origin

    got = _post(env)

    assert got.status_code == 200, got.text
    data = got.json()
    assert data["stale"] is False and data["origin"] == "2026-12-08T11:50:00Z"
    assert data["rows"][0]["ds"] == "2026-12-08T12:00:00Z"
    assert env.logged[0].origin == ORIGIN


def test_allow_stale_answers_at_the_windows_origin_when_it_is_behind(env: Env) -> None:
    env.now = env.now + 3 * STEP
    for sid in ("a", "b"):
        env.store.put(sid, ORIGIN + STEP)  # behind the new origin, ahead of the old one

    assert _post(env).status_code == 409
    data = _post(env, allow_stale=True).json()

    assert data["stale"] is True and data["origin"] == "2026-12-08T12:00:00Z"


def test_allow_stale_never_moves_forward(env: Env) -> None:
    # Every period of the window is after the origin: that is newer data, not an answer.
    later = [ORIGIN + STEP, ORIGIN + 2 * STEP]
    env.store.rows["a"] = ([1.0, 2.0], [_key(t) for t in later], _key(later[-1]))

    for allow in (False, True):
        got = _post(env, series=["a"], allow_stale=allow)
        assert got.status_code == 409
        assert got.json()["detail"]["stale"] == ["a"]


def test_online_store_failure_is_503_for_forecast_and_features(env: Env) -> None:
    env.store.down = True
    client = TestClient(env.app)
    forecast = _post(env)
    features = client.get("/v1/online/features", params={"spec": NAME, "series_id": "a"})
    assert forecast.status_code == features.status_code == 503
    assert "unavailable" in forecast.json()["detail"]
    assert env.logged == []


def test_malformed_online_data_is_500_with_a_message(env: Env) -> None:
    ys, keys, end = env.store.rows["a"]
    env.store.rows["a"] = (ys[:-1], keys, end)  # one value short

    forecast = _post(env, series=["a"])
    features = TestClient(env.app).get(
        "/v1/online/features", params={"spec": NAME, "series_id": "a"}
    )

    assert forecast.status_code == features.status_code == 500
    assert "values but" in forecast.json()["detail"]


TARGET = "2026-12-08T12:14:00Z"  # inside the second bar (12:10 to 12:20), h=2


def test_without_a_target_the_answer_has_no_target_fields(env: Env) -> None:
    data = _post(env).json()

    assert "target_period" not in data and "h" not in data
    assert set(data) == {
        "spec",
        "spec_version",
        "model_version",
        "origin",
        "as_of",
        "stale",
        "rows",
    }
    assert env.logged[0].target is None


def test_a_target_returns_one_row_per_series_for_its_period(env: Env) -> None:
    full = _post(env).json()["rows"]
    got = _post(env, target=TARGET)

    assert got.status_code == 200, got.text
    data = got.json()
    assert data["target_period"] == {"start": "2026-12-08T12:10:00Z", "end": "2026-12-08T12:20:00Z"}
    assert data["h"] == 2 and data["origin"] == "2026-12-08T11:50:00Z"
    assert [(r["series_id"], r["ds"], r["h"]) for r in data["rows"]] == [
        ("a", "2026-12-08T12:10:00Z", 2),
        ("b", "2026-12-08T12:10:00Z", 2),
    ]
    assert data["rows"] == [r for r in full if r["h"] == 2]  # same numbers, mean and quantiles
    assert set(data["rows"][0]["quantiles"]) == {"q10", "q50", "q90"}


def test_a_target_at_a_bar_start_belongs_to_that_bar(env: Env) -> None:
    data = _post(env, target="2026-12-08T12:00:00Z").json()

    assert data["h"] == 1 and data["target_period"]["start"] == "2026-12-08T12:00:00Z"


def test_the_request_log_records_the_target(env: Env) -> None:
    got = _post(env, target=TARGET)

    record = env.logged[0]
    assert record.target == datetime(2026, 12, 8, 12, 14, tzinfo=UTC)
    assert record.response == got.json()  # the logged response is the filtered one


def test_a_target_works_with_a_model_version(env: Env) -> None:
    env.principal = Principal("m", frozenset({"modeler"}))
    data = _post(env, target=TARGET, model_version=1).json()

    assert data["model_version"] == 1 and len(data["rows"]) == 2


def test_a_target_works_with_allow_stale_and_answers_at_the_windows_origin(env: Env) -> None:
    env.now = env.now + 3 * STEP
    for sid in ("a", "b"):
        env.store.put(sid, ORIGIN + STEP)  # origin 12:00; the target 12:14 is now h=1

    data = _post(env, target=TARGET, allow_stale=True).json()

    assert data["stale"] is True and data["origin"] == "2026-12-08T12:00:00Z"
    assert data["h"] == 1 and data["target_period"]["start"] == "2026-12-08T12:10:00Z"


def test_a_target_keeps_the_series_limit(env: Env) -> None:
    got = _post(env, target=TARGET, series=["a", "b", "c", "d"])

    assert got.status_code == 413


def test_a_naive_target_is_422(env: Env) -> None:
    got = _post(env, target="2026-12-08T12:14:00")

    assert got.status_code == 422
    assert env.logged == []


@pytest.mark.parametrize(
    ("target", "reason", "boundary"),
    [
        ("2026-12-08T11:55:00Z", "already_observed", "2026-12-08T12:00:00Z"),
        ("2026-12-08T11:50:00Z", "already_observed", "2026-12-08T12:00:00Z"),
        ("2026-12-08T12:40:00Z", "beyond_horizon", "2026-12-08T12:30:00Z"),
    ],
)
def test_an_unanswerable_target_is_422_with_its_boundary(
    env: Env, target: str, reason: str, boundary: str
) -> None:
    got = _post(env, target=target)

    assert got.status_code == 422
    detail = got.json()["detail"]
    assert detail["reason"] == reason and detail["boundary"] == boundary.replace("Z", "+00:00")
    assert boundary.replace("Z", "+00:00") in detail["message"]
    assert env.logged == []


def test_a_target_in_the_forecast_gap_is_422_naming_the_first_forecastable_period() -> None:
    env = Env(gap=2)
    env.store.put("a", ORIGIN)

    got = _post(env, series=["a"], target="2026-12-08T12:14:00Z")  # h=1 and 2 are the gap

    assert got.status_code == 422
    detail = got.json()["detail"]
    assert (
        detail["reason"] == "in_forecast_gap" and detail["boundary"] == "2026-12-08T12:20:00+00:00"
    )
    assert env.logged == []
    ok = _post(env, series=["a"], target="2026-12-08T12:20:00Z").json()
    assert ok["h"] == 3


def test_a_target_in_a_night_is_422_naming_the_next_period() -> None:
    days = [date(2026, 12, d) for d in range(1, 31)]
    session = CalendarGrid(days, "UTC", STEP, (clock_time(0, 0), clock_time(12, 20)))
    env = Env(grid=session)
    env.store.put("a", ORIGIN)

    got = _post(env, series=["a"], target="2026-12-08T13:00:00Z")

    assert got.status_code == 422
    detail = got.json()["detail"]
    assert detail["reason"] == "not_a_period" and detail["boundary"] == "2026-12-09T00:00:00+00:00"
    assert "2026-12-09T00:00:00+00:00" in detail["message"]
    assert env.logged == []


def test_a_target_error_does_not_run_the_model(env: Env) -> None:
    calls: list[int] = []
    inner = env.cache.get_served(NAME, None)[1].model
    original = inner.predict
    inner.predict = lambda *a, **k: calls.append(1) or original(*a, **k)  # type: ignore[method-assign]

    assert _post(env, target="2026-12-08T11:55:00Z").status_code == 422
    assert calls == []


@pytest.mark.parametrize(
    "target", ["2026-12-08T11:55:00Z", "2026-12-08T12:40:00Z", "2026-12-09T03:00:00Z"]
)
def test_retrying_with_the_boundary_of_a_422_is_answered(env: Env, target: str) -> None:
    refused = _post(env, target=target)
    assert refused.status_code == 422

    boundary = refused.json()["detail"]["boundary"]
    retried = _post(env, target=boundary)

    assert retried.status_code == 200, retried.text
    assert retried.json()["target_period"]["start"] == boundary.replace("+00:00", "Z")


def test_retrying_after_the_forecast_gap_and_a_night_is_answered() -> None:
    gap_env = Env(gap=2)
    gap_env.store.put("a", ORIGIN)
    refused = _post(gap_env, series=["a"], target="2026-12-08T12:14:00Z")
    assert (
        _post(gap_env, series=["a"], target=refused.json()["detail"]["boundary"]).status_code == 200
    )

    days = [date(2026, 12, d) for d in range(1, 31)]
    night = Env(grid=CalendarGrid(days, "UTC", STEP, (clock_time(0, 0), clock_time(12, 20))))
    night.store.put("a", ORIGIN)
    refused = _post(night, series=["a"], target="2026-12-08T12:25:00Z")
    assert refused.json()["detail"]["reason"] == "not_a_period"
    assert (
        _post(night, series=["a"], target=refused.json()["detail"]["boundary"]).status_code == 200
    )


@pytest.mark.parametrize(
    ("target", "reason"),
    [
        ("9999-12-31T23:59:59.999999Z", "beyond_horizon"),
        ("0001-01-01T00:00:00+05:00", "already_observed"),
        ("0001-01-01T00:00:00Z", "already_observed"),
    ],
)
def test_an_extreme_target_is_422_never_500(env: Env, target: str, reason: str) -> None:
    got = _post(env, target=target)

    assert got.status_code == 422, got.text
    assert got.json()["detail"]["reason"] == reason


def test_the_target_row_is_chosen_by_its_time_not_by_the_model_numbering_of_h(env: Env) -> None:
    model = env.cache.get_served(NAME, None)[1].model
    original = model.predict

    def renumbered(*a: Any, **k: Any) -> Any:
        out = original(*a, **k)
        table = out.table
        at = table.schema.get_field_index("h")
        table = table.set_column(
            at, "h", pc.subtract(pa.scalar(5, pa.int32()), table["h"])
        )  # 1..4 become 4..1
        return type(out)(table, out.quantiles)

    model.predict = renumbered  # type: ignore[method-assign]
    data = _post(env, target=TARGET).json()

    assert data["h"] == 2
    assert [r["ds"] for r in data["rows"]] == ["2026-12-08T12:10:00Z"] * 2


def test_a_model_without_exactly_one_row_per_series_at_the_target_is_500(env: Env) -> None:
    model = env.cache.get_served(NAME, None)[1].model
    original = model.predict

    def shifted(*a: Any, **k: Any) -> Any:
        out = original(*a, **k)
        table = out.table
        at = table.schema.get_field_index("ds")
        table = table.set_column(at, "ds", pc.add(table["ds"], pa.scalar(timedelta(hours=1))))
        return type(out)(table, out.quantiles)

    model.predict = shifted  # type: ignore[method-assign]
    got = _post(env, target=TARGET)

    assert got.status_code == 500
    assert "target" in got.json()["detail"]
    assert env.logged == []


def test_the_openapi_schema_has_target_fields_only_on_the_targeted_answer(env: Env) -> None:
    spec = TestClient(env.app).get("/openapi.json").json()
    schemas = spec["components"]["schemas"]

    assert "target_period" not in schemas["ForecastOut"]["properties"]
    assert "h" not in schemas["ForecastOut"]["properties"]
    assert {"target_period", "h"} <= set(schemas["TargetForecastOut"]["required"])


def test_a_stale_answer_with_a_target_is_matched_at_the_origin_it_is_made_at(env: Env) -> None:
    env.now = env.now + 3 * STEP  # the clock's origin is 12:20; the window ends at 12:00
    for sid in ("a", "b"):
        env.store.put(sid, ORIGIN + STEP)

    assert _post(env, target=TARGET).status_code == 409  # never silently stale
    data = _post(env, target=TARGET, allow_stale=True).json()

    # 12:14 is already observed against the clock origin but still forecastable from 12:00.
    assert data["stale"] is True and data["origin"] == "2026-12-08T12:00:00Z"
    assert data["h"] == 1


def test_openapi_declares_the_api_key_header(env: Env) -> None:
    spec = TestClient(env.app).get("/openapi.json").json()

    (scheme,) = spec["components"]["securitySchemes"].values()
    assert (scheme["type"], scheme["in"], scheme["name"]) == ("apiKey", "header", "X-API-Key")
    assert spec["paths"][URL]["post"]["security"]
