"""Smoke test of the whole peyto stack running in Docker Compose.

Drives one real forecast through the running containers: register a spec, load observations
into the feature store, backtest, train, promote, materialize and predict through the API, then
read the published forecast, ask serve for the same origin and look the spec up in the console.
Prints a PASS/FAIL table per service and exits non-zero on any failure.

Bring the stack up first (see docs/deploy.md, "Live checks and the cloud smoke")::

    PEYTO_SERVE_SPECS=smoke_10m docker compose -p peyto-smoke --profile serve up -d --build
    uv run python scripts/compose_smoke.py

With ``--plugin NAME`` the spec uses that plugin instead of ``seasonal_naive``. For a model that
only runs in its own image (the dev-docker deployment after ``peyto-model image build``, see
docs/deploy.md), backtest, train and predict run in containers started by the
``model-launcher``, and serve must refuse the champion, because online serving runs in-process::

    PEYTO_SMOKE_PROJECT=peyto uv run python scripts/compose_smoke.py --plugin needs_extra_dep

With ``--cloud`` the same pipeline runs against the cloud overlay, which the script starts and
removes itself (``scripts/cloud_smoke.py``)::

    uv run python scripts/compose_smoke.py --cloud [--keep]

Environment (defaults match compose.yaml):
    PEYTO_SMOKE_PROJECT  compose project name (peyto-smoke)
    PEYTO_SMOKE_API_URL, PEYTO_SMOKE_SERVE_URL, PEYTO_SMOKE_CONSOLE_URL, PEYTO_SMOKE_MLFLOW_URL
    PEYTO_SMOKE_MARQUEZ_URL  Marquez API on the host (http://127.0.0.1:5002)
    PEYTO_SMOKE_LINEAGE_NAMESPACE  OpenLineage job namespace (forecast-platform)
    PEYTO_SMOKE_TIMEOUT  seconds to wait for each job or readiness probe (240)

Database access stays inside the containers (neither Postgres publishes a host port): the
first admin key comes from ``peyto-api create-key`` (so does the scheduler's ``service`` key,
written into the scheduler container at the end) and the observations are loaded by a short
script run in the ``api`` container as the ``feature_loader`` login.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

__all__ = ["main"]

SPEC_NAME = "smoke_10m"
DEFAULT_PLUGIN = "seasonal_naive"
DEFAULT_PLUGIN_VERSION = ">=0.1,<1"
IN_PROCESS_ONLY = "online serving runs in-process"  # serve's refusal of an image-only champion
SERIES = ("s0", "s1", "s2")
HORIZON = 6
QUANTILES = ("q10", "q50", "q90")
POLL_SECONDS = 2.0
LINEAGE_KINDS = ("backtest", "train", "predict", "promote")  # job kinds that must reach Marquez
FLOAT32_RTOL = 1e-6  # published columns are float4
REPO_ROOT = Path(__file__).resolve().parent.parent

LONG_RUNNING = (
    "postgres",
    "feast-db",
    "marquez-db",
    "marquez",
    "mlflow",
    "api",
    "worker-exp",
    "worker-inf",
    "scheduler",
    "serve",
    "console",
)
ONE_SHOTS = ("migrate", "feast-apply")
ALL_SERVICES = (*ONE_SHOTS, *LONG_RUNNING)

# Runs in the api container (it has psycopg, pyarrow and peyto) as the feature_loader login.
# loaded_at is now: the key includes it, so re-running the test in one period does not collide.
LOAD_SNIPPET = """
import json, sys
from datetime import UTC, datetime, timedelta
import psycopg
from peyto.features.postgres import load_feast_observations
from peyto.testing.synthetic import make_inputs
from peyto.timegrid import FixedGrid, last_complete

grid = FixedGrid(timedelta(minutes=10), "UTC")
lag = timedelta(minutes=2)
now = datetime.now(UTC)
origin = last_complete(grid, now, lag)
history = make_inputs(grid, n_series=3, n_periods=200, horizon=6, at=now, data_lag=lag).history
with psycopg.connect(
    host="feast-db", user="feature_loader", dbname="peyto_features", autocommit=True
) as conn:
    n = load_feast_observations(conn, history, datetime.now(UTC))
print(json.dumps({"origin": origin.start.isoformat(), "rows": n}))
"""


def _display_state(info: dict[str, Any]) -> str:
    state = str(info.get("State", "missing"))
    return f"exited({info.get('ExitCode')})" if state == "exited" else state


@dataclass
class Report:
    """Per-service check results."""

    checks: dict[str, list[tuple[bool, str]]] = field(default_factory=dict)
    containers: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    services: tuple[str, ...] = ALL_SERVICES

    def record(self, service: str, ok: bool, detail: str) -> bool:
        """Store one check outcome and echo it."""
        self.checks.setdefault(service, []).append((ok, detail))
        print(f"  [{'ok' if ok else 'FAIL'}] {service}: {detail}", flush=True)
        return ok

    def table(self) -> bool:
        """Print the PASS/FAIL table; True when every service passed."""
        rows = []
        for service in self.services:
            items = self.checks.get(service, [])
            infos = self.containers.get(service, [])
            states = [_display_state(info) for info in infos]
            state = ",".join(dict.fromkeys(states)) if states else "missing"
            names = ", ".join(info.get("Name", "-") for info in infos) or "-"
            ok = bool(items) and all(good for good, _ in items)
            failures = "; ".join(text for good, text in items if not good)
            rows.append((service, names, state, ok, failures))
        width = max(len(r[1]) for r in rows)
        print(f"\n{'SERVICE':<12} {'CONTAINER':<{width}} {'STATE':<11} RESULT")
        for service, name, state, ok, failures in rows:
            print(
                f"{service:<12} {name:<{width}} {state:<11} {'PASS' if ok else 'FAIL'}  {failures}"
            )
        return all(r[3] for r in rows)


class SmokeError(Exception):
    """A step failed; the flow stops and the table is printed."""


def compose(project: str, *args: str, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    """Run ``docker compose -p project --profile serve ...`` from the repo root."""
    cmd = ["docker", "compose", "-p", project, "--profile", "serve", *args]
    return subprocess.run(
        cmd, input=stdin, capture_output=True, text=True, check=False, cwd=REPO_ROOT, timeout=300
    )


Runner = Callable[..., subprocess.CompletedProcess[str]]  # run("exec", "-T", ..., stdin=...)


def check_containers(run: Runner, report: Report, one_shots: tuple[str, ...] = ONE_SHOTS) -> None:
    """Every expected service has its own container; long-running ones run, one-shots exit 0."""
    done = run("ps", "-a", "--format", "json")
    if done.returncode != 0:
        raise SmokeError(f"docker compose ps failed: {done.stderr.strip()}")
    text = done.stdout.strip()
    parsed = (
        json.loads(text) if text.startswith("[") else [json.loads(x) for x in text.splitlines()]
    )
    report.containers = group_by_service(parsed)
    ids = [c["ID"] for c in parsed]
    report.record("postgres", len(set(ids)) == len(ids), f"{len(ids)} distinct containers")
    for service in report.services:
        infos = report.containers.get(service)
        if not infos:
            report.record(service, False, "no container")
            continue
        ok, detail = service_status(infos, one_shot=service in one_shots)
        report.record(service, ok, detail)


def group_by_service(containers: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group ``docker compose ps`` entries by service (a replicated service has several)."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for info in containers:
        grouped.setdefault(info["Service"], []).append(info)
    return grouped


def service_status(infos: list[dict[str, Any]], one_shot: bool) -> tuple[bool, str]:
    """Judge every container of one service: one-shots exited 0, others running and healthy.

    A service passes only when all of its replicas do; the detail names each failing one.
    """
    problems: list[str] = []
    for info in infos:
        if one_shot:
            if not (info["State"] == "exited" and info["ExitCode"] == 0):
                problems.append(
                    f"{info.get('Name', '-')}: state={info['State']} exit={info['ExitCode']}"
                )
            continue
        health = info.get("Health") or "none"
        if not (info["State"] == "running" and health in ("healthy", "none")):
            problems.append(f"{info.get('Name', '-')}: state={info['State']} health={health}")
    if problems:
        return False, "; ".join(problems)
    return True, f"{len(infos)} container(s) {'done' if one_shot else 'running'}"


def wait_for(probe: Callable[[], str | None], what: str, timeout: float) -> None:
    """Poll ``probe`` (None means success, else the reason) until it succeeds or times out."""
    deadline = time.monotonic() + timeout
    reason: str | None = "never ran"
    while time.monotonic() < deadline:
        reason = probe()
        if reason is None:
            return
        time.sleep(POLL_SECONDS)
    raise SmokeError(f"timed out waiting for {what}: {reason}")


def http_status(client: httpx.Client, url: str) -> tuple[int | None, str]:
    """GET ``url``; returns (status or None on connection error, body text or error)."""
    try:
        resp = client.get(url)
    except httpx.HTTPError as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return resp.status_code, resp.text


def check_http(
    report: Report, client: httpx.Client, service: str, url: str, expect: str | None = None
) -> bool:
    """GET ``url`` expecting 200 (and ``expect`` in the body when given)."""
    code, body = http_status(client, url)
    ok = code == 200 and (expect is None or expect in body)
    return report.record(service, ok, f"GET {url} -> {code}" + ("" if ok else f" {body[:200]}"))


def create_key(project: str, principal: str, roles: str) -> str:
    """Create an API key through the api container's ``peyto-api create-key`` bootstrap."""
    done = compose(
        project, "exec", "-T", "api", "peyto-api", "create-key", "--principal", principal,
        "--roles", roles,
    )  # fmt: skip
    key = done.stdout.strip()
    if done.returncode != 0 or not key.startswith("pk_"):
        raise SmokeError(f"create-key {principal} failed: {done.stderr.strip() or key}")
    return key


def spec_document(
    plugin: str = DEFAULT_PLUGIN, plugin_version: str = DEFAULT_PLUGIN_VERSION
) -> dict[str, Any]:
    """The smoke spec: 10-minute fixed grid, Feast-backed target, seasonal-naive by default.

    Another plugin runs with its default params, so it must not need any.
    """
    return {
        "metadata": {"name": SPEC_NAME, "owner": "smoke-test"},
        "data": {
            "series_keys": ["entity_id"],
            "target": {"feature_view": "target_values", "column": "y"},
            "features": {
                "feast_project": "forecasting",
                "feature_service": "target_values_v1",
                "history": {"feature_view": "target_recent", "column": "y_window"},
                "static": [],
                "lags": {"source": "plugin"},
                "history_window": 400,
            },
        },
        "time": {
            "timezone": "UTC",
            "grid": {"kind": "fixed", "every": "10m"},
            "data_lag": "2m",
            "runs": [{"name": "tick", "on": "period", "steps": ["predict"], "deadline": "3650d"}],
        },
        "model": {
            "plugin": plugin,
            "plugin_version": plugin_version,
            "params": {"season_length": 5} if plugin == DEFAULT_PLUGIN else {},
            "quantiles": [0.1, 0.5, 0.9],
            "seed": 42,
        },
        "horizon": {"steps": HORIZON, "gap": 0},
        "backtest": {
            "strategy": "expanding",
            "n_origins": 6,
            "step": 5,
            "metrics": ["wape"],
            "breakdowns": ["h"],
        },
        # Synthetic data cannot beat the seasonal-naive benchmark by a margin: the gate only
        # requires the evidence to exist; backtest, loadability and approval still run.
        "promotion": {
            "gate": {
                "metric": "skill_vs_snaive",
                "min": -1.0,
                "coverage_band": None,
                "approval": "required",
            }
        },
        "monitoring": {"actuals": {"feature_service": "labels_daily_v1"}},
    }


class Api:
    """Thin authenticated client of the control-plane API."""

    def __init__(self, base: str, client: httpx.Client | None = None) -> None:
        self.base = base
        self.client = client if client is not None else httpx.Client(timeout=30)

    def call(self, method: str, path: str, key: str, ok: tuple[int, ...], **kw: Any) -> Any:
        """One request; raises SmokeError with the body unless the status is in ``ok``."""
        resp = self.client.request(method, f"{self.base}{path}", headers={"X-API-Key": key}, **kw)
        if resp.status_code not in ok:
            raise SmokeError(f"{method} {path} -> {resp.status_code}: {resp.text[:400]}")
        return resp.json() if resp.content else None

    def wait_jobs(self, key: str, job_ids: list[str], timeout: float, what: str) -> None:
        """Wait until every job SUCCEEDED; fail fast on FAILED/CANCELLED, printing the states."""
        states: dict[str, str] = {}

        def probe() -> str | None:
            for job_id in job_ids:
                job = self.call("GET", f"/v1/jobs/{job_id}", key, (200,))
                states[job_id] = f"{job['kind']}={job['state']} err={job['error']}"
                if job["state"] in ("FAILED", "CANCELLED", "DEAD"):
                    raise SmokeError(f"{what}: job {job_id} {states[job_id]}")
            pending = [s for s in states.values() if "=SUCCEEDED" not in s]
            return None if not pending else "; ".join(pending)

        try:
            wait_for(probe, what, timeout)
        except SmokeError as exc:
            print(f"job states: {states}", file=sys.stderr)
            raise exc


def load_observations(project: str, report: Report) -> str:
    """Load synthetic history as feature_loader inside the api container; returns the origin."""
    done = compose(project, "exec", "-T", "api", "python", "-", stdin=LOAD_SNIPPET)
    if done.returncode != 0:
        report.record("feast-db", False, f"load failed: {done.stderr.strip()[-300:]}")
        raise SmokeError("could not load observations")
    info = json.loads(done.stdout.strip().splitlines()[-1])
    report.record("feast-db", True, f"loaded {info['rows']} rows as feature_loader")
    origin: str = info["origin"]
    return origin


def register_spec(
    api: Api,
    modeler: str,
    report: Report,
    plugin: str = DEFAULT_PLUGIN,
    plugin_version: str = DEFAULT_PLUGIN_VERSION,
) -> None:
    """Register the smoke spec (the modeler key)."""
    document = spec_document(plugin, plugin_version)
    registered = api.call("POST", "/v1/specs", modeler, (200, 201), json=document)
    report.record("api", True, f"spec {SPEC_NAME} v{registered['version']} ({plugin}) registered")


def train_and_promote(
    api: Api, keys: dict[str, str], origin: str, report: Report, timeout: float
) -> None:
    """Backtest and train at ``origin``, then promote the new version to champion."""
    modeler, approver, viewer = keys["modeler"], keys["approver"], keys["viewer"]

    def submit(kind: str) -> str:
        body = {"spec": SPEC_NAME, "kind": kind, "origin": origin}
        job = api.call("POST", "/v1/runs", modeler, (202,), json=body)
        return str(job["job_id"])

    backtest = submit("backtest")
    api.wait_jobs(modeler, [backtest], timeout, "backtest")
    train = submit("train")
    api.wait_jobs(modeler, [train], timeout, "train")
    report.record("worker-exp", True, "backtest and train jobs SUCCEEDED")

    versions = api.call("GET", f"/v1/models/{SPEC_NAME}/versions", viewer, (200,))
    version = max(v["number"] for v in versions)
    api.call(
        "PUT", f"/v1/models/{SPEC_NAME}/aliases/champion", approver, (200,),
        json={"version": version, "reason": "compose smoke test"},
    )  # fmt: skip
    report.record("mlflow", True, f"model v{version} registered and promoted to champion")


def official_chain(
    api: Api, keys: dict[str, str], origin: str, tag: str, report: Report, timeout: float
) -> dict[tuple[str, int], dict[str, Any]]:
    """Materialize and predict through a chain; returns the published rows read back."""
    viewer = keys["viewer"]
    # An official predict step of a chain carries no pin: the worker resolves @champion (I-25).
    chain = api.call(
        "POST", "/v1/chains", keys["admin"], (200, 201),
        json={
            "spec": SPEC_NAME,
            "steps": ["materialize", "predict"],
            "origin": origin,
            "as_of": "at_run",  # the observations were loaded after the period's own as_of
            "materialize_trigger": f"smoke-{tag}",
        },
    )  # fmt: skip
    wait_for(
        lambda: chain_status(api, viewer, chain["chain_id"], timeout), "official chain", timeout
    )
    report.record("worker-inf", True, "materialize and champion-resolved predict chain SUCCEEDED")
    published = published_forecast(api, viewer, origin)
    report.record("api", True, f"published forecast read: {len(published)} rows at {origin}")
    return published


def run_flow(
    project: str,
    report: Report,
    urls: dict[str, str],
    namespace: str,
    timeout: float,
    plugin: str = DEFAULT_PLUGIN,
    plugin_version: str = DEFAULT_PLUGIN_VERSION,
) -> None:
    """Spec -> observations -> backtest -> train -> promote -> materialize -> predict -> reads."""
    api = Api(urls["api"])
    tag = secrets.token_hex(3)
    keys = {
        "admin": create_key(project, f"smoke-admin-{tag}", "admin"),
        "modeler": create_key(project, f"smoke-modeler-{tag}", "modeler"),
        "approver": create_key(project, f"smoke-approver-{tag}", "approver"),
        "viewer": create_key(project, f"smoke-viewer-{tag}", "viewer"),
    }
    report.record("api", True, "bootstrapped admin/modeler/approver/viewer keys (peyto-api)")

    register_spec(api, keys["modeler"], report, plugin, plugin_version)
    origin = load_observations(project, report)
    train_and_promote(api, keys, origin, report, timeout)
    published = official_chain(api, keys, origin, tag, report, timeout)
    if plugin == DEFAULT_PLUGIN:
        check_serve(report, urls["serve"], keys["viewer"], published, origin, timeout)
    else:
        check_serve_refuses(report, urls["serve"], timeout)
    check_console(report, urls["console"])
    # Before the scheduler fires its own chains: their refused (already published) predicts end
    # ABORTED and would replace the smoke chain's COMPLETED run as the job's latest run.
    check_lineage(report, urls["marquez"], namespace, timeout)
    check_scheduler(project, report, tag, timeout)


def install_scheduler_key(project: str, key: str) -> None:
    """Write the scheduler's key where the container reads it (re-read on every tick)."""
    done = compose(
        project, "exec", "-T", "scheduler", "sh", "-c",
        "umask 077 && cat > /var/lib/peyto/scheduler/key", stdin=key,
    )  # fmt: skip
    if done.returncode != 0:
        raise SmokeError(f"could not install the scheduler key: {done.stderr.strip()}")


def check_scheduler(project: str, report: Report, tag: str, timeout: float) -> None:
    """The scheduler container authenticates with its own service key and fires a chain.

    This runs last: with a key it plans the spec's last hour of periods, which must not race
    the flow's own official run of the same origin.
    """
    key = create_key(project, f"smoke-scheduler-{tag}", "service")
    install_scheduler_key(project, key)

    def fired() -> str | None:
        logs = compose(project, "logs", "--no-log-prefix", "scheduler").stdout
        return None if f"fired spec={SPEC_NAME}" in logs else "no fired line in the scheduler log"

    wait_for(fired, "the scheduler's first tick", timeout)
    report.record("scheduler", True, "own service key accepted; ticked and fired a chain")


def chain_status(api: Api, key: str, chain_id: str, timeout: float) -> str | None:
    """None once the chain SUCCEEDED; raises on failure, else the current status."""
    view = api.call("GET", f"/v1/chains/{chain_id}", key, (200,))
    steps = [f"{s['kind']}={s['state']}({s['error']})" for s in view["steps"]]
    if view["status"] in ("FAILED", "CANCELLED"):
        raise SmokeError(f"chain {view['status']}: {steps}")
    return None if view["status"] == "SUCCEEDED" else f"{view['status']} {steps}"


def published_forecast(api: Api, key: str, origin: str) -> dict[tuple[str, int], dict[str, Any]]:
    """All published rows of the smoke spec at ``origin`` keyed by (series_id, h)."""
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    cursor: str | None = None
    while True:
        params = {"spec": SPEC_NAME, "origin": origin, **({"cursor": cursor} if cursor else {})}
        page = api.call("GET", "/v1/forecasts", key, (200,), params=params)
        rows.update({(r["series_id"], r["h"]): r for r in page["items"]})
        cursor = page["next_cursor"]
        if cursor is None:
            break
    if len(rows) != len(SERIES) * HORIZON:
        raise SmokeError(f"expected {len(SERIES) * HORIZON} published rows, got {len(rows)}")
    return rows


def check_serve(
    report: Report,
    base: str,
    viewer: str,
    published: dict[tuple[str, int], dict[str, Any]],
    origin: str,
    timeout: float,
) -> None:
    """serve becomes ready, then returns the published numbers for the same origin."""
    client = httpx.Client(base_url=base, timeout=30)
    check_http(report, client, "serve", f"{base}/healthz")

    def ready() -> str | None:
        code, body = http_status(client, "/readyz")
        return None if code == 200 else f"{code} {body[:200]}"

    # serve only loads the champion on its next refresh (PEYTO_SERVE_REFRESH_SECONDS, 60s).
    wait_for(ready, "serve /readyz", timeout)
    report.record("serve", True, "GET /readyz -> 200")
    check_online_forecast(report, httpx.Client(timeout=30), base, viewer, published, origin)


def check_serve_refuses(report: Report, base: str, timeout: float) -> None:
    """serve refuses an image-only champion by name instead of loading it."""
    client = httpx.Client(base_url=base, timeout=30)

    def refused() -> str | None:
        # The status is no signal: serve answers 200 with PEYTO_SERVE_SPECS=* or while an
        # earlier champion stays loaded. Only this spec's entry under "refused" counts.
        code, body = http_status(client, "/readyz")
        try:
            reason = json.loads(body).get("refused", {}).get(SPEC_NAME, "")
        except (ValueError, AttributeError):
            reason = ""
        return None if IN_PROCESS_ONLY in str(reason) else f"{code} {body[:200]}"

    # serve only looks at the champion on its next refresh (PEYTO_SERVE_REFRESH_SECONDS, 60s).
    wait_for(refused, "serve to refuse the image-only champion", timeout)
    report.record("serve", True, f"refuses the image-only champion ({IN_PROCESS_ONLY})")


def check_online_forecast(
    report: Report,
    client: httpx.Client,
    base: str,
    viewer: str,
    published: dict[tuple[str, int], dict[str, Any]],
    origin: str,
) -> None:
    """``POST {base}/v1/online/forecast`` equals the published rows of the same origin."""
    body = {"spec": SPEC_NAME, "series": list(SERIES)}
    headers = {"X-API-Key": viewer}
    url = f"{base}/v1/online/forecast"
    resp = client.post(url, json=body, headers=headers)
    if resp.status_code == 409:  # the clock moved past the origin's history: still same origin
        resp = client.post(url, json={**body, "allow_stale": True}, headers=headers)
    if resp.status_code != 200:
        raise SmokeError(f"serve forecast -> {resp.status_code}: {resp.text[:300]}")
    online = resp.json()
    mismatches = compare(published, online)
    ok = not mismatches and online["origin"].startswith(origin[:16])
    report.record(
        "serve", ok, f"online forecast equals published ({len(online['rows'])} rows, "
        f"stale={online['stale']}, origin={online['origin']})"
        + ("" if ok else f" {mismatches[:3]}"),
    )  # fmt: skip


def compare(published: dict[tuple[str, int], dict[str, Any]], online: dict[str, Any]) -> list[str]:
    """Differences between published rows and the online response (float32 tolerance)."""
    problems: list[str] = []
    if len(online["rows"]) != len(published):
        problems.append(f"row count {len(online['rows'])} != {len(published)}")
    for row in online["rows"]:
        stored = published.get((row["series_id"], row["h"]))
        if stored is None:
            problems.append(f"unexpected {row['series_id']} h={row['h']}")
            continue
        pairs = [(row["mean"], stored["yhat"])] + [
            (row["quantiles"][q], stored[q]) for q in QUANTILES
        ]
        problems += [
            f"{row['series_id']} h={row['h']}: {a} != {b}"
            for a, b in pairs
            if not math.isclose(a, b, rel_tol=FLOAT32_RTOL, abs_tol=1e-6)
        ]
    return problems


def check_console(report: Report, base: str) -> None:
    """The console renders the spec's chains and published forecast."""
    client = httpx.Client(base_url=base, timeout=30)
    check_http(report, client, "console", f"{base}/healthz")
    for path in (f"/chains?spec={SPEC_NAME}", f"/publishing?spec={SPEC_NAME}"):
        check_http(report, client, "console", f"{base}{path}", expect=SPEC_NAME)


def marquez_jobs(client: httpx.Client, base: str, namespace: str) -> list[dict[str, Any]]:
    """Every job Marquez holds in ``namespace`` (empty while the namespace does not exist).

    Each job carries its runs under ``runs`` (newest first), so a caller can accept any
    COMPLETED run rather than only the latest one.
    """
    resp = client.get(f"{base}/api/v1/namespaces/{namespace}/jobs", params={"limit": 1000})
    if resp.status_code == 404:
        return []
    resp.raise_for_status()
    jobs: list[dict[str, Any]] = resp.json()["jobs"]
    for job in jobs:
        name = quote(job["name"], safe="")
        runs = client.get(f"{base}/api/v1/namespaces/{namespace}/jobs/{name}/runs")
        runs.raise_for_status()
        job["runs"] = runs.json().get("runs", [])
    return jobs


def has_completed_run(job: dict[str, Any]) -> bool:
    """True when any run of ``job`` (see ``marquez_jobs``) is COMPLETED, not just the latest."""
    runs = [*job.get("runs", []), job.get("latestRun") or {}]
    return any(run.get("state") == "COMPLETED" for run in runs)


def check_lineage(
    report: Report,
    base: str,
    namespace: str,
    timeout: float,
    fetch: Callable[[], list[dict[str, Any]]] | None = None,
) -> None:
    """Marquez has a COMPLETED run for each of the smoke spec's lineage jobs, by exact name.

    Events carry no ``parent`` run facet (Marquez would rename such a job), so each job is
    ``<spec>.<kind>``. Any COMPLETED run counts: the scheduler's own chains may have started
    a newer run, which would hide the smoke chain's from ``latestRun``. ``fetch`` replaces the
    HTTP read of the jobs (with their ``runs``; the cloud overlay does not publish Marquez, so
    its smoke asks from inside the stack).
    """
    client = httpx.Client(timeout=10)
    found: dict[str, str] = {}

    def probe() -> str | None:
        jobs = fetch() if fetch is not None else marquez_jobs(client, base, namespace)
        for kind in LINEAGE_KINDS:
            wanted = f"{SPEC_NAME}.{kind}"
            if any(job["name"] == wanted and has_completed_run(job) for job in jobs):
                found[kind] = wanted
        missing = [k for k in LINEAGE_KINDS if k not in found]
        return None if not missing else f"no COMPLETED run yet for {missing}"

    try:
        wait_for(probe, "lineage events in Marquez", timeout)
    except (SmokeError, httpx.HTTPError) as exc:
        report.record("marquez", False, f"lineage: {exc}")
        return
    report.record("marquez", True, f"jobs with a COMPLETED run: {sorted(found.values())}")


def main(argv: Sequence[str] | None = None) -> int:
    """Run every check against the stack; returns the process exit code.

    Without ``--cloud`` the dev stack must already be running. With ``--cloud`` the smoke test
    generates secrets, starts the cloud overlay itself and removes it afterwards.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--cloud", action="store_true", help="run against the cloud overlay")
    parser.add_argument("--keep", action="store_true", help="with --cloud: leave the stack up")
    parser.add_argument(
        "--plugin", default=DEFAULT_PLUGIN, help="model plugin of the spec (not with --cloud)"
    )
    parser.add_argument(
        "--plugin-version",
        default=DEFAULT_PLUGIN_VERSION,
        help=f"version range of --plugin (default {DEFAULT_PLUGIN_VERSION!r})",
    )
    args = parser.parse_args(argv)
    if args.cloud and (args.plugin, args.plugin_version) != (
        DEFAULT_PLUGIN,
        DEFAULT_PLUGIN_VERSION,
    ):
        parser.error("--plugin runs against the dev stack only")
    if args.cloud:
        from cloud_smoke import run_cloud

        return run_cloud(keep=args.keep)
    env = os.environ.get
    project = env("PEYTO_SMOKE_PROJECT", "peyto-smoke")
    urls = {
        "api": env("PEYTO_SMOKE_API_URL", "http://127.0.0.1:8000"),
        "serve": env("PEYTO_SMOKE_SERVE_URL", "http://127.0.0.1:8001"),
        "console": env("PEYTO_SMOKE_CONSOLE_URL", "http://127.0.0.1:8002"),
        "mlflow": env("PEYTO_SMOKE_MLFLOW_URL", "http://127.0.0.1:5000"),
        "marquez": env("PEYTO_SMOKE_MARQUEZ_URL", "http://127.0.0.1:5002"),
    }
    namespace = env("PEYTO_SMOKE_LINEAGE_NAMESPACE", "forecast-platform")
    timeout = float(env("PEYTO_SMOKE_TIMEOUT", "240"))
    report = Report()
    probe = httpx.Client(timeout=10)
    print(f"compose project {project}")
    try:
        check_containers(lambda *a, **k: compose(project, *a, **k), report)
        wait_for(
            lambda: None if http_status(probe, f"{urls['mlflow']}/health")[0] == 200 else "health",
            "mlflow /health",
            timeout,
        )
        check_http(report, probe, "mlflow", f"{urls['mlflow']}/health", expect="OK")
        check_http(report, probe, "marquez", f"{urls['marquez']}/api/v1/namespaces")
        for path in ("healthz", "readyz"):
            api_url = f"{urls['api']}/{path}"

            def api_ready(url: str = api_url, name: str = path) -> str | None:
                return None if http_status(probe, url)[0] == 200 else name

            wait_for(api_ready, f"api /{path}", timeout)
            report.record("api", True, f"GET /{path} -> 200")
        run_flow(project, report, urls, namespace, timeout, args.plugin, args.plugin_version)
    except (SmokeError, httpx.HTTPError, subprocess.SubprocessError) as exc:
        print(f"\nsmoke test aborted: {exc}", file=sys.stderr)
        report.record("api", False, f"aborted: {exc}"[:300])
    return 0 if report.table() else 1


if __name__ == "__main__":
    sys.exit(main())
