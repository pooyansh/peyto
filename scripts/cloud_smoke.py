"""End-to-end smoke test of the cloud overlay (``compose_smoke.py --cloud``).

Runs the pipeline of the dev smoke test (spec, data load, backtest, train, promote, chain,
published forecast, online forecast, console, lineage, scheduler) against ``compose.cloud.yaml``
under the project ``peyto-cloud``, plus the checks the overlay adds: key expiry and rotation, and
the SDK reading the same history as the worker with the read-only ``feature_reader`` login.

Everything a client does goes through Caddy at ``https://peyto.localhost:18443`` (the name
resolves to 127.0.0.1, the certificate is verified strictly against ``ca.crt``). The API key is
the bootstrap secret; observations are loaded by ``peyto-load`` as a one-off ``run --rm``; the
console and MLflow are reached through a scripted Dex login. Secrets are generated into a
temporary directory and the stack is always removed with ``down -v``. Marquez publishes no port,
so lineage is read from inside the ``api`` container.
"""

from __future__ import annotations

import json
import secrets
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq
from cloud_check import (
    FRONT_DOOR,
    HTTPS_PORT,
    Stack,
    _client,
    _login,
    _need,
    _resolve_public_host,
    file_stack,
    scratch_dir,
)
from compose_smoke import (
    SERIES,
    SPEC_NAME,
    Api,
    Report,
    SmokeError,
    check_containers,
    check_lineage,
    check_online_forecast,
    official_chain,
    register_spec,
    spec_document,
    train_and_promote,
    wait_for,
)

from peyto.secrets_cli.stores import SecretStore

__all__ = ["run_cloud"]

PROJECT = "peyto-cloud"
NAMESPACE = "forecast-platform"  # OpenLineage namespace of the overlay
REPO_ROOT = Path(__file__).resolve().parent.parent
ONE_SHOTS = ("migrate", "feast-apply", "bootstrap-key", "minio-init")
LONG_RUNNING = (
    "postgres", "feast-db", "marquez-db", "marquez", "minio", "mlflow", "api", "worker-exp",
    "worker-inf", "scheduler", "serve", "console", "caddy", "dex", "oauth2-proxy",
)  # fmt: skip
SERVICES = (*ONE_SHOTS, *LONG_RUNNING)
HISTORY_PROBE = REPO_ROOT / "scripts" / "cloud_history_probe.py"
OBSERVATION_DATASET = "target_values"  # the feature view the smoke spec reads
EXPIRY_SECONDS = 6
GRACE_SECONDS = 15
KEY_MARGIN_SECONDS = 2.0
PROBE_PERIODS = 200
SERVE_REPLICAS = 2  # compose.cloud.yaml
SERVE_PROBES = 12  # round robin: enough requests to reach every replica
LINEAGE_JOBS = (
    "import json, sys, urllib.error, urllib.parse, urllib.request\n"
    "base = f'http://marquez:5000/api/v1/namespaces/{sys.argv[1]}/jobs'\n"
    "def get(url):\n"
    "    return json.loads(urllib.request.urlopen(url, timeout=10).read().decode())\n"
    "try:\n"
    "    jobs = get(base + '?limit=1000')['jobs']\n"
    "    for job in jobs:\n"
    "        name = urllib.parse.quote(job['name'], safe='')\n"
    "        job['runs'] = get(f'{base}/{name}/runs')['runs']\n"
    "except urllib.error.HTTPError as exc:\n"
    "    if exc.code != 404:\n"
    "        raise\n"
    "    jobs = []\n"
    "print(json.dumps({'jobs': jobs}))\n"
)


def _wait_ready(client: httpx.Client, timeout: float) -> None:
    """The API answers ``/v1/readyz`` through Caddy."""

    def api_ready() -> str | None:
        try:
            code = client.get(f"{FRONT_DOOR}/v1/readyz").status_code
        except httpx.HTTPError as exc:
            return type(exc).__name__
        return None if code == 200 else f"readyz {code}"

    wait_for(api_ready, "api /v1/readyz through caddy", timeout)


def _create_key(api: Api, admin: str, principal: str, roles: list[str], **extra: str) -> str:
    created = api.call(
        "POST", "/v1/keys", admin, (201,), json={"principal": principal, "roles": roles, **extra}
    )
    return str(created["key"])


def _status(client: httpx.Client, key: str) -> int:
    return client.get(f"{FRONT_DOOR}/v1/specs", headers={"X-API-Key": key}).status_code


def _sleep_until(deadline: float) -> None:
    time.sleep(max(0.0, deadline - time.monotonic()))


def check_key_lifecycle(
    report: Report, client: httpx.Client, api: Api, admin: str, stack: Stack, tag: str
) -> None:
    """An expired key gets 401; rotation keeps the old key valid for the grace period only.

    Both waits run on one timeline: the expiring key and the rotated one are set up together,
    so the checks wait for the expiry and then for the end of the grace period, not for the sum.
    """
    short = _create_key(api, admin, f"smoke-expiring-{tag}", ["viewer"], expires_in="6s")
    started = time.monotonic()
    before = _status(client, short)

    principal = f"smoke-rotated-{tag}"
    old = _create_key(api, admin, principal, ["viewer"])
    done = stack.run(
        "exec", "-T", "api", "peyto-api", "rotate-key",
        "--principal", principal, "--grace", f"{GRACE_SECONDS}s",
    )  # fmt: skip
    graced = time.monotonic()
    new = done.stdout.strip()
    if done.returncode != 0 or not new.startswith("pk_"):
        raise SmokeError(f"rotate-key failed: {done.stderr.strip()[-300:]}")
    during = (_status(client, new), _status(client, old))

    _sleep_until(started + EXPIRY_SECONDS + KEY_MARGIN_SECONDS)
    after = _status(client, short)
    report.record(
        "api", before == 200 and after == 401, f"expiring key: {before} before, {after} after"
    )
    _sleep_until(graced + GRACE_SECONDS + KEY_MARGIN_SECONDS)
    after_grace = (_status(client, new), _status(client, old))
    ok = during == (200, 200) and after_grace == (200, 401)
    report.record(
        "api", ok, f"rotate-key: (new, old) {during} in the grace period, {after_grace} after it"
    )


def load_observations(stack: Stack, report: Report, workdir: Path) -> tuple[str, str, str]:
    """Load the synthetic history with ``peyto-load`` (one-off tasks); returns the run's times.

    The history goes to the Feast table (what the workers read) and to ``features.observations``
    (what the SDK reads with the ``feature_reader`` login), with one knowledge time.

    Returns:
        ``(origin, loaded_at, spec_text)``: ISO origin, ISO knowledge time and the spec as JSON.
    """
    from peyto.testing.synthetic import make_inputs
    from peyto.timegrid import FixedGrid, last_complete

    grid = FixedGrid(timedelta(minutes=10), "UTC")
    lag = timedelta(minutes=2)
    now = datetime.now(UTC)
    origin = last_complete(grid, now, lag)
    history = make_inputs(
        grid, n_series=len(SERIES), n_periods=PROBE_PERIODS, horizon=6, at=now, data_lag=lag
    ).history
    path = workdir / "obs.parquet"
    pq.write_table(history, path)
    workdir.chmod(0o755)
    path.chmod(0o644)
    loaded_at = datetime.now(UTC).isoformat()
    for target in ("feast", "postgres"):
        done = stack.run(
            "run", "--rm", "--no-deps", "-T", "-v", f"{workdir}:/data:ro", "peyto-load",
            "--target", target, "--dataset", OBSERVATION_DATASET, "--file", "/data/obs.parquet",
            "--loaded-at", loaded_at,
        )  # fmt: skip
        if done.returncode != 0:
            report.record("feast-db", False, f"peyto-load {target}: {done.stderr.strip()[-300:]}")
            raise SmokeError("could not load observations")
        report.record("feast-db", True, f"peyto-load --target {target}: {done.stdout.strip()}")
    return origin.start.isoformat(), loaded_at, json.dumps(spec_document())


def _history_digest(stack: Stack, service: str, args: list[str]) -> dict[str, Any]:
    if service == "sdk-client":
        done = stack.run(
            "run", "--rm", "--no-deps", "-T", service, *args, stdin=HISTORY_PROBE.read_text()
        )
    else:
        done = stack.run(
            "exec", "-T", service, "python", "-", *args, stdin=HISTORY_PROBE.read_text()
        )
    last = done.stdout.strip().splitlines()[-1:] or [""]
    if done.returncode != 0 or not last[0].startswith("{"):
        raise SmokeError(f"history probe in {service} failed: {done.stderr.strip()[-300:]}")
    digest: dict[str, Any] = json.loads(last[0])
    return digest


def check_sdk_history(stack: Stack, report: Report, times: tuple[str, str, str]) -> None:
    """``build_inputs`` with the ``feature_reader`` login equals what the worker reads.

    The one-off ``sdk-client`` container sits on the data network and holds only the read-only
    reader DSN; the worker reads the same period through Feast with its own login.
    """
    origin, loaded_at, spec = times
    args = [spec, origin, loaded_at]
    sdk = _history_digest(stack, "sdk-client", args)
    worker = _history_digest(stack, "worker-exp", args)
    ok = sdk == worker and sdk["rows"] > 0 and sdk["series"] == list(SERIES)
    report.record(
        "feast-db", ok,
        f"SDK build_inputs as feature_reader: {sdk['rows']} rows, last {sdk['last_ds']}; "
        f"worker history {'identical' if sdk == worker else f'DIFFERENT {worker}'}",
    )  # fmt: skip


def check_console_and_mlflow(report: Report, store: SecretStore) -> None:
    """A scripted admin login reaches the console pages of the spec and MLflow."""
    with _resolve_public_host(), _client(_need(store, "ca.crt")) as session:
        for path in (f"/chains?spec={SPEC_NAME}", f"/publishing?spec={SPEC_NAME}"):
            page = (
                _login(session, store, "admin", path)
                if path.startswith("/ch")
                else (session.get(f"{FRONT_DOOR}{path}"))
            )
            ok = page.status_code == 200 and SPEC_NAME in page.text
            report.record("console", ok, f"GET {path} through SSO -> {page.status_code}")
        health = session.get(f"{FRONT_DOOR}/mlflow/health")
        report.record(
            "mlflow", health.status_code == 200, f"GET /mlflow/health -> {health.status_code}"
        )


def _marquez_jobs(stack: Stack, namespace: str) -> list[dict[str, Any]]:
    done = stack.run("exec", "-T", "api", "python", "-c", LINEAGE_JOBS, namespace)
    try:
        jobs: list[dict[str, Any]] = json.loads(done.stdout)["jobs"]
    except (ValueError, KeyError) as exc:
        raise SmokeError(f"marquez read failed: {done.stderr.strip()[-200:]}") from exc
    return jobs


def check_scheduler(stack: Stack, report: Report) -> None:
    """The scheduler, holding its own ``service`` key, fires a chain on one ``--once`` tick.

    The daemon keeps its long tick, so nothing races the flow; the one-off tick runs in the
    same container, with the same key and environment.
    """
    done = stack.run(
        "exec", "-T", "scheduler", "peyto-scheduler", "--api", "http://api:8000", "--once"
    )  # the daemon gets --api from its command line, so a one-off tick needs it too
    fired = f"fired spec={SPEC_NAME}" in done.stdout + done.stderr
    report.record(
        "scheduler",
        done.returncode == 0 and fired,
        "own service key accepted; one --once tick fired a chain"
        if fired
        else f"--once tick (exit {done.returncode}) fired nothing: {done.stderr.strip()[-200:]}",
    )


def run_flow(
    stack: Stack, report: Report, store: SecretStore, workdir: Path, timeout: float
) -> None:
    """The whole pipeline through the front door."""
    admin = _need(store, "bootstrap_admin_key")
    tag = secrets.token_hex(3)
    with _resolve_public_host(), _client(_need(store, "ca.crt")) as client:
        api = Api(FRONT_DOOR, client)
        _wait_ready(client, timeout)
        report.record("api", _status(client, "pk_" + "0" * 64) == 401, "unknown key -> 401")
        keys = {
            "admin": admin,
            "modeler": _create_key(api, admin, f"smoke-modeler-{tag}", ["modeler"]),
            "approver": _create_key(api, admin, f"smoke-approver-{tag}", ["approver"]),
            "viewer": _create_key(api, admin, f"smoke-viewer-{tag}", ["viewer"]),
        }
        report.record("api", True, "bootstrap admin key from the secret file works; keys created")
        register_spec(api, keys["modeler"], report)
        times = load_observations(stack, report, workdir)
        check_sdk_history(stack, report, times)
        origin = times[0]
        train_and_promote(api, keys, origin, report, timeout)
        published = official_chain(api, keys, origin, tag, report, timeout)
        wait_for(
            lambda: _serve_ready(client, keys["viewer"]),
            "every serve replica to load the champion",
            timeout,
        )
        check_online_forecast(report, client, FRONT_DOOR, keys["viewer"], published, origin)
        check_lineage(report, "", NAMESPACE, timeout, fetch=lambda: _marquez_jobs(stack, NAMESPACE))
        check_key_lifecycle(report, client, api, admin, stack, tag)
    check_console_and_mlflow(report, store)
    check_scheduler(stack, report)


def _serve_ready(client: httpx.Client, key: str) -> str | None:
    """None once every serve replica has answered a forecast with 200 through Caddy."""
    body = {"spec": SPEC_NAME, "series": list(SERIES), "allow_stale": True}
    ready: set[str] = set()
    last = "no answer"
    for _ in range(SERVE_PROBES):
        resp = client.post(
            f"{FRONT_DOOR}/v1/online/forecast", json=body, headers={"X-API-Key": key}
        )
        if resp.status_code == 200:
            ready.add(resp.headers.get("x-peyto-instance", "-"))
        else:
            last = f"{resp.status_code} {resp.text[:120]}"
        if len(ready) >= SERVE_REPLICAS:
            return None
    return f"{len(ready)}/{SERVE_REPLICAS} serve replicas ready (last failure: {last})"


def run_cloud(keep: bool = False, timeout: float = 300.0) -> int:
    """Start the overlay, run every check, remove it; returns the process exit code."""
    from peyto.secrets_cli.catalog import ensure_local_secrets
    from peyto.secrets_cli.stores import FileStore

    report = Report(services=SERVICES)
    print(f"compose project {PROJECT} (cloud overlay)")
    with scratch_dir("peyto-cloudsmoke-", keep) as tmp:
        store = FileStore(tmp / "secrets")
        workdir = tmp / "obs"
        workdir.mkdir()
        ensure_local_secrets(store, https_port=int(HTTPS_PORT))
        stack = file_stack(store, PROJECT, {"PEYTO_SCHEDULER_TICK": "1h"})
        try:
            up = stack.run("up", "-d", "--build")
            if up.returncode != 0:
                print(up.stderr[-3000:], file=sys.stderr)
                raise SmokeError("the stack did not start")
            check_containers(stack.run, report, ONE_SHOTS)
            run_flow(stack, report, store, workdir, timeout)
        except (SmokeError, httpx.HTTPError, subprocess.SubprocessError) as exc:
            print(f"\nsmoke test aborted: {exc}", file=sys.stderr)
            report.record("api", False, f"aborted: {exc}"[:300])
        finally:
            if not keep:
                stack.run("down", "-v", "--remove-orphans")
    return 0 if report.table() else 1
