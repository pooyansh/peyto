"""The serve HTTP contract against fakes (no database, no Feast)."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient
from serve_fakes import NAME, ORIGIN, STEP, Env

from peyto.api.deps import Principal
from peyto.features.keys import target_key as _key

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
