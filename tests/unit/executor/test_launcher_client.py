"""The launcher client against ``httpx.MockTransport``."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from peyto.executor.launcher_client import LauncherExecutor
from peyto.executor.port import (
    ExecutorUnavailable,
    ImageRef,
    ImageUnavailable,
    PreparedRun,
    RunHandle,
)
from peyto.runner.contract import RunRequest

KEY = "a" * 32
LAUNCH = "0123456789abcdef"
IMAGE = ImageRef.parse(f"reg.example:5000/peyto/models@sha256:{'c' * 64}")
NOW = datetime(2026, 12, 12, tzinfo=UTC)


def _handle_json(**changes: Any) -> dict[str, Any]:
    body = {
        "kind": "docker", "role": "train", "run_key": KEY, "launch_id": LAUNCH, "ref": "cid",
        "run_dir": "", "image": str(IMAGE), "started_at": "2026-12-12T00:00:00Z",
        "queue": "experiment",
    }  # fmt: skip
    return {**body, **changes}


def _executor(
    handler: Any, tmp_path: Path, token: str | None = "secret-token"
) -> tuple[LauncherExecutor, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        response: httpx.Response = handler(request)
        return response

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    client = httpx.Client(
        transport=httpx.MockTransport(record), base_url="http://launcher", headers=headers
    )
    return LauncherExecutor("http://launcher", tmp_path, token=token, client=client), seen


def _prepared(tmp_path: Path) -> PreparedRun:
    request = RunRequest(
        op="fit", role="train", run_key=KEY, model_identity="img", plugin="p", plugin_version="1",
        params={}, seed=1, quantiles=(0.5,), budget={}, origin=None, targets=(), steps_ahead=(),
        tz="UTC", folds=(), artifact_id=None,
        reuse=("launches/ffffffffffffffff/out/folds",),
    )  # fmt: skip
    return PreparedRun(request, LAUNCH, tmp_path / KEY, image=IMAGE, job_id="j", queue="experiment")


def test_client_roundtrip(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/runs":
            return httpx.Response(201, json=_handle_json())
        if request.method == "GET":
            return httpx.Response(200, json={"state": "exited", "exit_code": 137, "oom": True})
        if request.url.path.endswith("/kill"):
            return httpx.Response(202, json={"status": "stopping"})
        return httpx.Response(204)

    executor, seen = _executor(handler, tmp_path)
    handle = executor.start(_prepared(tmp_path))
    sent = json.loads(seen[0].content)
    assert sent["image"] == str(IMAGE) and sent["profile"] == "default"
    assert sent["reuse_launches"] == ["ffffffffffffffff"] and sent["queue"] == "experiment"
    assert seen[0].headers["authorization"] == "Bearer secret-token"
    assert handle.kind == "launcher" and handle.run_dir == str(tmp_path / KEY)
    status = executor.status(handle)
    assert (status.state, status.exit_code, status.oom) == ("exited", 137, True)
    executor.kill(handle, "cancel")
    launch = tmp_path / KEY / "launches" / LAUNCH
    launch.mkdir(parents=True)
    executor.cleanup(handle)
    assert not launch.exists()
    assert [r.method for r in seen] == ["POST", "GET", "POST", "DELETE"]


def test_status_404_is_gone(tmp_path: Path) -> None:
    executor, _ = _executor(lambda r: httpx.Response(404, json={"detail": "no such run"}), tmp_path)
    handle = RunHandle.from_json(_handle_json(kind="launcher", run_dir=str(tmp_path)))
    assert executor.status(handle).state == "gone"


def test_client_connection_error_is_ExecutorUnavailable(tmp_path: Path) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    executor, _ = _executor(refuse, tmp_path)
    with pytest.raises(ExecutorUnavailable):
        executor.start(_prepared(tmp_path))
    with pytest.raises(ExecutorUnavailable):
        executor.check_image(IMAGE)


def test_client_404_image_is_ImageUnavailable(tmp_path: Path) -> None:
    executor, _ = _executor(
        lambda r: httpx.Response(404, json={"detail": "not in registry"}), tmp_path
    )
    with pytest.raises(ImageUnavailable, match="not in registry"):
        executor.check_image(IMAGE)
    with pytest.raises(ImageUnavailable):
        executor.start(_prepared(tmp_path))


def test_client_403_is_ImageUnavailable_and_5xx_is_transient(tmp_path: Path) -> None:
    refused, _ = _executor(lambda r: httpx.Response(403, json={"detail": "not allowed"}), tmp_path)
    with pytest.raises(ImageUnavailable):
        refused.check_image(IMAGE)
    down, _ = _executor(lambda r: httpx.Response(503, json={"detail": "docker down"}), tmp_path)
    with pytest.raises(ExecutorUnavailable):
        down.check_image(IMAGE)


def test_list_runs_maps_run_dirs_to_this_side(tmp_path: Path) -> None:
    executor, _ = _executor(lambda r: httpx.Response(200, json=[_handle_json()]), tmp_path)
    (handle,) = executor.list_runs()
    assert handle.kind == "launcher" and handle.run_dir == str(tmp_path / KEY)


def test_from_env(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="PEYTO_LAUNCHER_URL"):
        LauncherExecutor.from_env({})
    built = LauncherExecutor.from_env(
        {"PEYTO_LAUNCHER_URL": "http://model-launcher:8090", "PEYTO_RUNS_DIR": str(tmp_path)}
    )
    assert built.kind == "launcher"


def test_terminal_launcher_answers_are_not_retried_for_a_day(tmp_path: Path) -> None:
    from peyto.executor.port import RunFailed

    for status in (401, 422):
        executor, _ = _executor(
            lambda r, s=status: httpx.Response(s, json={"detail": "bad token or field"}), tmp_path
        )
        with pytest.raises(RunFailed, match="bad token or field"):
            executor.start(_prepared(tmp_path))
        with pytest.raises(RunFailed):
            executor.status(RunHandle.from_json(_handle_json(kind="launcher", run_dir="x")))


def test_start_retries_the_same_launch_after_a_timeout(tmp_path: Path) -> None:
    bodies: list[dict[str, Any]] = []

    def flaky(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if len(bodies) < 3:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(201, json=_handle_json())

    executor, _ = _executor(flaky, tmp_path)
    handle = executor.start(_prepared(tmp_path))
    assert len(bodies) == 3 and handle.launch_id == LAUNCH
    assert {b["launch_id"] for b in bodies} == {LAUNCH}  # idempotent: one launch id throughout


def test_start_gives_up_as_unavailable_after_the_retries(tmp_path: Path) -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("no answer")

    executor, _ = _executor(down, tmp_path)
    with pytest.raises(ExecutorUnavailable):
        executor.start(_prepared(tmp_path))


def test_the_slow_calls_have_a_long_configurable_timeout(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    def record(request: httpx.Request) -> httpx.Response:
        seen[request.url.path] = request.extensions["timeout"]["read"]
        return httpx.Response(200, json={"ok": True, "state": "running"})

    executor, _ = _executor(record, tmp_path)
    executor._slow = 1234.0
    executor.check_image(IMAGE)
    executor.status(RunHandle.from_json(_handle_json(kind="launcher", run_dir="x")))
    assert seen["/images/check"] == 1234.0
    assert seen[f"/runs/{KEY}/{LAUNCH}"] != 1234.0
    built = LauncherExecutor.from_env(
        {"PEYTO_LAUNCHER_URL": "http://x", "PEYTO_LAUNCHER_START_TIMEOUT_SECONDS": "42"}
    )
    assert built._slow == 42.0
