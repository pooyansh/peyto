"""``peyto-launcher``: authentication, input checks and who sets the labels."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from peyto.executor.docker import LaunchSpec
from peyto.executor.launcher import LauncherSettings, create_app
from peyto.executor.port import ImageRef, ImageUnavailable, RunHandle, RunStatus

KEY = "a" * 32
LAUNCH = "0123456789abcdef"
REPO = "reg.example:5000/peyto/models"
DIGEST = "c" * 64
TOKEN = "t" * 20


class FakeBackend:
    """Records what the launcher asks of the Docker executor."""

    def __init__(self) -> None:
        self.launched: list[LaunchSpec] = []
        self.killed = threading.Event()
        self.release_kill = threading.Event()
        self.known: dict[tuple[str, str], RunHandle] = {}
        self.missing_image = False

    def launch(self, spec: LaunchSpec) -> RunHandle:
        self.launched.append(spec)
        handle = RunHandle(
            "docker", spec.role, spec.run_key, spec.launch_id, "cid", "", str(spec.image),
            datetime(2026, 12, 12, tzinfo=UTC), spec.queue,
        )  # fmt: skip
        self.known[(spec.run_key, spec.launch_id)] = handle
        return handle

    def find(self, run_key: str, launch_id: str) -> RunHandle | None:
        return self.known.get((run_key, launch_id))

    def status(self, handle: RunHandle) -> RunStatus:
        return RunStatus("exited", exit_code=137, oom=True)

    def kill(self, handle: RunHandle, reason: str) -> None:
        self.release_kill.wait(5)  # a slow kill: the HTTP answer must not wait for it
        self.killed.set()

    def cleanup(self, handle: RunHandle) -> None:
        self.known.pop((handle.run_key, handle.launch_id), None)

    def check_image(self, image: ImageRef) -> None:
        if self.missing_image:
            raise ImageUnavailable("not in the registry")

    def list_runs(self) -> list[RunHandle]:
        return list(self.known.values())


def _settings(**changes: Any) -> LauncherSettings:
    base: dict[str, Any] = {
        "token": TOKEN,
        "insecure_dev": False,
        "allowed_repos": frozenset({REPO}),
        "profiles": LauncherSettings.from_env(
            {"PEYTO_LAUNCHER_INSECURE_DEV": "1", "PEYTO_RUNS_VOLUME": "v",
             "PEYTO_EXECUTOR_PROFILES": '{"big": {"memory_mib": 8192}}'}
        ).profiles,
        "runs_volume": "runs",
        "deployment": "dep",
    }  # fmt: skip
    return LauncherSettings(**{**base, **changes})


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def client(backend: FakeBackend) -> TestClient:
    http = TestClient(create_app(_settings(), backend))
    http.headers["Authorization"] = f"Bearer {TOKEN}"
    return http


def _body(**changes: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "run_key": KEY,
        "launch_id": LAUNCH,
        "image": f"{REPO}@sha256:{DIGEST}",
        "profile": "default",
        "job": str(uuid4()),
        "queue": "experiment",
    }
    return {**body, **changes}


def test_requires_bearer_token(backend: FakeBackend) -> None:
    http = TestClient(create_app(_settings(), backend))
    assert http.post("/runs", json=_body()).status_code == 401
    http.headers["Authorization"] = "Bearer wrong"
    assert http.get("/runs").status_code == 401
    assert http.get("/healthz").status_code == 200  # the health check needs no token
    assert backend.launched == []


def test_insecure_dev_needs_no_token(backend: FakeBackend) -> None:
    http = TestClient(create_app(_settings(token=None, insecure_dev=True), backend))
    assert http.post("/runs", json=_body()).status_code == 201


def test_repo_allowlist_is_exact_match(client: TestClient, backend: FakeBackend) -> None:
    ok = client.post("/runs", json=_body())
    assert ok.status_code == 201 and ok.json()["run_key"] == KEY
    for other in (f"{REPO}-x", f"{REPO}/sub", "reg.example:5000/peyto"):
        refused = client.post("/runs", json=_body(image=f"{other}@sha256:{DIGEST}"))
        assert refused.status_code == 403
    assert len(backend.launched) == 1


def test_image_must_be_pinned_by_digest(client: TestClient) -> None:
    assert client.post("/runs", json=_body(image=f"{REPO}:latest")).status_code == 422


def test_unqualified_repo_config_rejected_at_start() -> None:
    env = {"PEYTO_LAUNCHER_TOKEN": TOKEN, "PEYTO_RUNS_VOLUME": "v"}
    for bad in ("peyto/models", "library/ubuntu", f"{REPO}@sha256:{DIGEST}", f"{REPO}:tag"):
        with pytest.raises(ValueError, match=r"fully qualified|registry/path"):
            LauncherSettings.from_env({**env, "PEYTO_LAUNCHER_ALLOWED_REPOS": bad})
    ok = LauncherSettings.from_env({**env, "PEYTO_LAUNCHER_ALLOWED_REPOS": f"{REPO}, localhost/x"})
    assert ok.allowed_repos == {REPO, "localhost/x"}


def test_empty_allowlist_refuses_every_image(backend: FakeBackend) -> None:
    http = TestClient(create_app(_settings(allowed_repos=frozenset()), backend))
    http.headers["Authorization"] = f"Bearer {TOKEN}"
    assert http.post("/runs", json=_body()).status_code == 403


def test_settings_need_a_token_or_the_dev_switch() -> None:
    with pytest.raises(ValueError, match="PEYTO_LAUNCHER_TOKEN"):
        LauncherSettings.from_env({"PEYTO_RUNS_VOLUME": "v"})


def test_rejects_unknown_profile(client: TestClient, backend: FakeBackend) -> None:
    assert client.post("/runs", json=_body(profile="huge")).status_code == 422
    assert client.post("/runs", json=_body(profile="big")).status_code == 201
    assert backend.launched[0].profile.memory_mib == 8192


def test_rejects_extra_fields(client: TestClient) -> None:
    for extra in ({"privileged": True}, {"binds": ["/:/host"]}, {"labels": {"a": "b"}}):
        assert client.post("/runs", json={**_body(), **extra}).status_code == 422
    assert client.post("/images/check", json={"image": "x", "extra": 1}).status_code == 422


@pytest.mark.parametrize(
    "changes",
    [
        {"run_key": "../x"},
        {"run_key": "A" * 32},
        {"run_key": "a" * 31},
        {"launch_id": "../../etc/pass"},
        {"launch_id": "a" * 17},
        {"reuse_launches": ["../x"]},
    ],
)
def test_rejects_bad_run_key_and_launch_id(client: TestClient, changes: dict[str, Any]) -> None:
    assert client.post("/runs", json=_body(**changes)).status_code == 422


def test_path_parameters_are_checked_too(client: TestClient) -> None:
    assert client.get(f"/runs/{'A' * 32}/{LAUNCH}").status_code == 422
    assert client.delete(f"/runs/{KEY}/xyz").status_code == 422


def test_rejects_unknown_queue_and_bad_job(client: TestClient) -> None:
    assert client.post("/runs", json=_body(queue="other")).status_code == 422
    assert client.post("/runs", json=_body(job="not-a-uuid")).status_code == 422


def test_labels_set_by_launcher_not_caller(client: TestClient, backend: FakeBackend) -> None:
    client.post("/runs", json=_body(queue="inference"))
    (spec,) = backend.launched
    assert spec.queue == "inference" and spec.run_key == KEY and spec.launch_id == LAUNCH
    # The launcher's own deployment goes into the labels in the Docker executor; no body field
    # can carry a label, mount, user or network.
    assert client.post("/runs", json=_body(labels={"peyto.deployment": "x"})).status_code == 422


def test_kill_returns_202_without_waiting(client: TestClient, backend: FakeBackend) -> None:
    client.post("/runs", json=_body())
    response = client.post(f"/runs/{KEY}/{LAUNCH}/kill", json={"reason": "cancel"})
    assert response.status_code == 202
    assert not backend.killed.is_set()  # the kill is still running in the background
    backend.release_kill.set()
    assert backend.killed.wait(5)


def test_status_delete_and_list(client: TestClient, backend: FakeBackend) -> None:
    client.post("/runs", json=_body())
    status = client.get(f"/runs/{KEY}/{LAUNCH}").json()
    assert status == {"state": "exited", "exit_code": 137, "oom": True}
    assert len(client.get("/runs").json()) == 1
    assert client.delete(f"/runs/{KEY}/{LAUNCH}").status_code == 204
    assert client.get(f"/runs/{KEY}/{LAUNCH}").status_code == 404
    assert client.delete(f"/runs/{KEY}/{LAUNCH}").status_code == 204  # idempotent


def test_image_check(client: TestClient, backend: FakeBackend) -> None:
    image = f"{REPO}@sha256:{DIGEST}"
    assert client.post("/images/check", json={"image": image}).json() == {"ok": True}
    backend.missing_image = True
    assert client.post("/images/check", json={"image": image}).status_code == 404
    other = f"reg.example:5000/other@sha256:{DIGEST}"
    assert client.post("/images/check", json={"image": other}).status_code == 403


def test_a_container_docker_refuses_is_a_422_not_a_retry(
    client: TestClient, backend: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    from peyto.executor.port import RunFailed

    def refuse(spec: LaunchSpec) -> RunHandle:
        raise RunFailed("Docker refused the model container: invalid mount")

    monkeypatch.setattr(backend, "launch", refuse)
    response = client.post("/runs", json=_body())
    assert response.status_code == 422 and "invalid mount" in response.json()["detail"]


def test_main_explains_docker_gid_when_the_socket_is_unreachable(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from peyto.executor import launcher
    from peyto.executor.port import ExecutorUnavailable

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise ExecutorUnavailable("cannot reach the Docker daemon: Permission denied")

    monkeypatch.setattr(launcher, "resolve_or_exit", lambda: None)
    monkeypatch.setattr(launcher, "DockerExecutor", refuse)
    monkeypatch.setenv("PEYTO_RUNS_VOLUME", "runs")
    monkeypatch.setenv("PEYTO_LAUNCHER_TOKEN", "t")
    assert launcher.main([]) == launcher.EXIT_BAD_CONFIG
    assert "DOCKER_GID" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("host", "env", "refused"),
    [
        ("0.0.0.0", {}, True),
        ("10.0.0.5", {}, True),
        ("127.0.0.1", {}, False),
        ("::1", {}, False),
        ("0.0.0.0", {"PEYTO_LAUNCHER_INSECURE_NETWORK": "internal"}, False),
        ("0.0.0.0", {"PEYTO_LAUNCHER_INSECURE_NETWORK": "yes"}, True),
    ],
)
def test_an_unauthenticated_launcher_needs_loopback_or_an_internal_network(
    host: str, env: dict[str, str], refused: bool
) -> None:
    from peyto.executor.launcher import insecure_bind_problem

    settings = _settings(token=None, insecure_dev=True)
    assert (insecure_bind_problem(settings, host, env) is not None) is refused


def test_a_launcher_with_a_token_may_listen_anywhere() -> None:
    from peyto.executor.launcher import insecure_bind_problem

    assert insecure_bind_problem(_settings(), "0.0.0.0", {}) is None


def test_main_refuses_to_start_unauthenticated_on_a_public_bind(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from peyto.executor import launcher

    monkeypatch.setattr(launcher, "resolve_or_exit", lambda: None)
    monkeypatch.setattr(launcher, "DockerExecutor", lambda *a, **k: object())
    monkeypatch.setattr(launcher.uvicorn, "run", lambda *a, **k: pytest.fail("it started"))
    monkeypatch.setenv("PEYTO_RUNS_VOLUME", "runs")
    monkeypatch.setenv("PEYTO_LAUNCHER_INSECURE_DEV", "1")
    monkeypatch.delenv("PEYTO_LAUNCHER_TOKEN", raising=False)
    monkeypatch.delenv("PEYTO_LAUNCHER_INSECURE_NETWORK", raising=False)
    assert launcher.main(["--host", "0.0.0.0"]) == launcher.EXIT_BAD_CONFIG
    assert "PEYTO_LAUNCHER_INSECURE_NETWORK" in capsys.readouterr().err


def test_main_gives_the_socket_hint_for_a_daemon_failure_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from peyto.executor import launcher

    monkeypatch.setattr(launcher, "resolve_or_exit", lambda: None)
    monkeypatch.delenv("PEYTO_RUNS_VOLUME", raising=False)
    monkeypatch.setenv("PEYTO_LAUNCHER_TOKEN", "t")
    assert launcher.main([]) == launcher.EXIT_BAD_CONFIG  # a missing volume: a config error
    assert "DOCKER_GID" not in capsys.readouterr().err
