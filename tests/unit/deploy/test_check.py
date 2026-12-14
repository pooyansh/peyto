"""Static checks and live probes of a deployment (no network: httpx.MockTransport).

The tests import httpx themselves; ``peyto.deploy.check`` imports it only inside ``run_probes``.
"""

from __future__ import annotations

import socket
from pathlib import Path

import httpx

from peyto.deploy.check import (
    compose_secret_names,
    missing_file_secrets,
    model_notes,
    probes_for,
    resolve_to_loopback,
    run_probes,
    stale_files,
)
from peyto.deploy.config import DeployConfig, load_config

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "deploy" / "examples"


def test_stale_files_lists_missing_and_changed_files(tmp_path: Path) -> None:
    (tmp_path / "a").write_text("same\n")
    (tmp_path / "b").write_text("old\n")
    assert stale_files({"a": "same\n", "b": "new\n", "c": "x\n"}, tmp_path) == ["b", "c"]


def test_the_overlay_secret_names_are_read_despite_compose_tags() -> None:
    names = compose_secret_names(ROOT)
    assert "dsn_api" in names and "ca.crt" in names and "dex_config" in names
    assert names == sorted(names)


def test_missing_file_secrets_names_what_is_absent(tmp_path: Path) -> None:
    (tmp_path / "dsn_api").write_text("x")
    (tmp_path / "alert_webhook").write_text("")  # empty is present: alerts are optional
    assert missing_file_secrets(["alert_webhook", "dsn_api", "dsn_serve"], tmp_path) == [
        "dsn_serve"
    ]


def _client(routes: dict[str, httpx.Response], seen: list[str]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return routes.get(request.url.path, httpx.Response(404))

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_cloud_probes_expect_api_health_and_a_login_redirect_for_console_and_mlflow() -> None:
    config = load_config(EXAMPLES / "cloud.peyto.deploy.yaml")
    login = httpx.Response(302, headers={"location": "https://peyto.localhost:8443/dex/auth?x=1"})
    seen: list[str] = []
    with _client({"/healthz": httpx.Response(200), "/": login, "/mlflow/": login}, seen) as client:
        results = run_probes(probes_for(config), client)
    assert [r.ok for r in results] == [True, True, True]
    assert seen == ["/healthz", "/", "/mlflow/"]
    assert all(p.url.startswith("https://peyto.localhost:8443/") for p in probes_for(config))


def test_a_console_without_sign_in_fails_the_probe() -> None:
    config = load_config(EXAMPLES / "cloud.peyto.deploy.yaml")
    seen: list[str] = []
    with _client({"/healthz": httpx.Response(200), "/": httpx.Response(200)}, seen) as client:
        results = run_probes(probes_for(config), client)
    console = next(r for r in results if r.probe.name == "console sign-in")
    assert not console.ok
    assert console.detail.startswith("expected 302, got 200")


def test_dev_probes_hit_each_published_port() -> None:
    config = load_config(EXAMPLES / "dev.peyto.deploy.yaml")
    urls = [p.url for p in probes_for(config)]
    assert urls == [
        "http://127.0.0.1:8000/healthz",
        "http://127.0.0.1:8002/healthz",
        "http://127.0.0.1:5000/health",
        "http://127.0.0.1:8001/healthz",
    ]


def test_a_connection_error_is_a_failed_probe_not_a_crash() -> None:
    config = load_config(EXAMPLES / "dev.peyto.deploy.yaml")

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(refuse)) as client:
        results = run_probes(probes_for(config), client)
    assert not any(r.ok for r in results)
    assert results[0].detail == "ConnectError"


def test_resolve_to_loopback_maps_only_the_public_name() -> None:
    with resolve_to_loopback("peyto.localhost"):
        addr = socket.getaddrinfo("peyto.localhost", 443)[0][4][0]
    assert addr == "127.0.0.1"


def _dex(folder: Path, issuer: str) -> None:
    import json

    (folder / "dex_config").write_text(json.dumps({"issuer": issuer, "secret": "s3cr3t-x"}))


def test_a_dex_issuer_with_the_wrong_port_names_both_ports_and_nothing_else(
    tmp_path: Path,
) -> None:
    from peyto.deploy.check import dex_port_problem

    _dex(tmp_path, "https://peyto.localhost:8443/dex")
    problem = dex_port_problem(tmp_path, 9443)
    assert problem is not None
    assert "8443" in problem and "9443" in problem
    assert "peyto-secrets init --store file --https-port 9443" in problem
    assert "s3cr3t-x" not in problem


def test_a_dex_issuer_with_the_right_port_or_no_file_has_no_problem(tmp_path: Path) -> None:
    from peyto.deploy.check import dex_port_problem

    assert dex_port_problem(tmp_path, 8443) is None  # missing file: reported elsewhere
    _dex(tmp_path, "https://peyto.localhost:8443/dex")
    assert dex_port_problem(tmp_path, 8443) is None


def test_an_unreadable_dex_config_is_a_problem_without_its_content(tmp_path: Path) -> None:
    from peyto.deploy.check import dex_port_problem

    (tmp_path / "dex_config").write_text("not json s3cr3t-x")
    problem = dex_port_problem(tmp_path, 8443)
    assert problem is not None and "s3cr3t-x" not in problem


def test_resolve_to_loopback_can_map_to_another_address() -> None:
    with resolve_to_loopback("peyto.localhost", "127.0.0.2"):
        addr = socket.getaddrinfo("peyto.localhost", 443)[0][4][0]
    assert addr == "127.0.0.2"


def test_aws_probes_expect_health_and_a_cognito_redirect_for_console_and_mlflow() -> None:
    config = load_config(EXAMPLES / "aws.peyto.deploy.yaml")
    login = httpx.Response(
        302,
        headers={"location": "https://prod-peyto-1.auth.ca-central-1.amazoncognito.com/login?x=1"},
    )
    seen: list[str] = []
    with _client({"/healthz": httpx.Response(200), "/": login, "/mlflow/": login}, seen) as client:
        results = run_probes(probes_for(config), client)
    assert [r.ok for r in results] == [True, True, True]
    assert seen == ["/healthz", "/", "/mlflow/"]
    assert [p.url for p in probes_for(config)] == [
        "https://peyto.example.com/healthz",
        "https://peyto.example.com/",
        "https://peyto.example.com/mlflow/",
    ]


def test_an_aws_console_that_redirects_elsewhere_fails_the_probe() -> None:
    config = load_config(EXAMPLES / "aws.peyto.deploy.yaml")
    elsewhere = httpx.Response(302, headers={"location": "https://evil.example.org/login"})
    seen: list[str] = []
    with _client({"/healthz": httpx.Response(200), "/": elsewhere}, seen) as client:
        results = run_probes(probes_for(config), client)
    assert not next(r for r in results if r.probe.name == "console sign-in").ok


def _ecs_config(network: str) -> DeployConfig:
    ecs = load_config(EXAMPLES / "aws-ecs.peyto.deploy.yaml")
    return ecs.model_copy(update={"models": ecs.models.model_copy(update={"network": network})})


def test_ecs_endpoints_prints_the_cost_note() -> None:
    notes = model_notes(_ecs_config("endpoints"))
    assert len(notes) == 1 and notes[0].startswith("note:") and "$45" in notes[0]


def test_ecs_nat_warns_that_models_reach_the_internet() -> None:
    (note,) = model_notes(_ecs_config("nat"))
    assert note.startswith("warning:")
    assert "model containers can reach the internet through the NAT" in note


def test_other_executors_have_no_model_notes() -> None:
    assert model_notes(load_config(EXAMPLES / "aws.peyto.deploy.yaml")) == []
