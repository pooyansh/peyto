"""Live check of the cloud overlay (compose.cloud.yaml): databases and front door.

Generates throw-away secrets, starts the databases, ``migrate``, ``bootstrap-key``, MinIO,
MLflow, one worker and ``caddy`` (with everything caddy waits for) under the project
``peyto-cloudcheck``, asserts what the overlay promises, then removes everything (``down -v``)::

    uv run python scripts/cloud_check.py [--keep]

Checks: (a) migrate and bootstrap-key exit 0; (b) a TCP login without TLS is rejected even with
the right password; (c) a TCP login without a password is rejected; (d) ``sslmode=require`` with
the right password works for api_role (and a wrong password fails); (e) the local socket needs a
password for roles other than ``postgres``; (f) both API keys were registered; (g) only caddy
publishes host ports, on 127.0.0.1; (h) through caddy alone (HTTPS with the local CA ``ca.crt``,
on port 18443 so a dev stack does not clash) the console and MLflow redirect to the
login (MLflow lives under ``/mlflow`` on the main site), the API and serve answer without SSO,
and repeated requests to the API and to serve each
show two distinct ``X-Peyto-Instance`` values; (i) with one replica of each killed, every request
still succeeds and only the survivor answers; (j) SSO: an unauthenticated console request is sent
to Dex, a scripted login reaches the console with the right role for
each demo user, identity headers forged by the client are not trusted, MLflow needs the same
login, and no secret value appears in the SSO containers' configuration; (k) artifacts: a model
registered by peyto's own MLflow registry from a worker container that holds no storage
credentials lands in the MinIO ``mlflow`` bucket, MinIO has no host port and sits on the data
network only, the MLflow UI and REST work behind the login, and no database or MinIO secret value
appears in the command, environment, process list or logs of mlflow, minio and the peyto services;
MLflow's MinIO login is a bucket-scoped user (it lists its bucket, cannot create buckets or
administer) and the MLflow container has no MinIO root credential.
Needs Docker and Compose >= 2.24.4.
Exits 0 when every check passes. Passwords are never printed.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import socket
import ssl
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import httpx
from make_secrets import PUBLIC_HOST

REPO_ROOT = Path(__file__).resolve().parent.parent
PROJECT = "peyto-cloudcheck"
SERVICES = (
    "postgres",
    "feast-db",
    "marquez-db",
    "migrate",
    "bootstrap-key",
    "caddy",
    "dex",
    "oauth2-proxy",
    "minio",
    "minio-init",
    "mlflow",
    "worker-exp",
)
MIN_SECRET_LEN = 8
WAIT_SECONDS = 120.0
POLL_SECONDS = 2.0
PSQL_TARGET = "host=postgres dbname=forecast_app user=api_role"
HTTPS_PORT = "18443"
FRONT_DOOR = f"https://peyto.localhost:{HTTPS_PORT}"
MLFLOW_DOOR = f"{FRONT_DOOR}/mlflow"
SSO_SERVICES = ("dex", "oauth2-proxy")
STORAGE_SERVICES = ("mlflow", "minio")
MINIO_SECRETS = (
    "minio_root_user",
    "minio_root_password",
    "minio_mlflow_user",
    "minio_mlflow_password",
    "minio_aws_credentials",
)
CLIENT_SERVICES = ("api", "worker-exp")  # they talk to MLflow only, never to MinIO
PROBE = REPO_ROOT / "scripts" / "cloud_register_probe.py"
PROBE_TIMEOUT = 300.0
HTTP_TIMEOUT = 15.0
REDIRECTS = (301, 302, 303, 307)
REPLICAS = 2
SPREAD_ROUNDS = 40
FAILOVER_REQUESTS = 10
FORGED = {
    "X-Auth-Request-User": "mallory@peyto.localhost",
    "X-Auth-Request-Email": "mallory@peyto.localhost",
    "X-Auth-Request-Groups": "peyto-admin",
}
ROLE_RE = re.compile(r'class="who"[^>]*>([^<]*)<')
FORM_ACTION_RE = re.compile(r'<form[^>]*action="([^"]*)"')
SPREAD_WAIT_SECONDS = 60.0

__all__ = ["FRONT_DOOR", "HTTPS_PORT", "Stack", "main"]


class Stack:
    """A thin wrapper around ``docker compose`` for one project (the check's by default)."""

    def __init__(
        self, secrets_dir: Path, project: str = PROJECT, env: dict[str, str] | None = None
    ) -> None:
        self.env = {
            **os.environ,
            "PEYTO_SECRETS_HOST_DIR": str(secrets_dir),
            "PEYTO_HTTPS_PORT": HTTPS_PORT,
            **(env or {}),
        }
        self.base = [
            "docker",
            "compose",
            "-p",
            project,
            "-f",
            "compose.yaml",
            "-f",
            "compose.cloud.yaml",
        ]

    def run(
        self, *args: str, extra_env: dict[str, str] | None = None, stdin: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        """Run ``docker compose`` with ``args``; never raises on a non-zero exit."""
        env = {**self.env, **(extra_env or {})}
        return subprocess.run(
            [*self.base, *args],
            cwd=REPO_ROOT,
            env=env,
            input=stdin,
            text=True,
            capture_output=True,
            check=False,
            timeout=PROBE_TIMEOUT if stdin is not None else None,
        )

    def exit_code(self, service: str) -> int | None:
        """Exit code of a one-shot service; None if it has not exited within the timeout."""
        deadline = time.monotonic() + WAIT_SECONDS
        while time.monotonic() < deadline:
            code = self._exit_code_now(service)
            if code is not None:
                return code
            time.sleep(POLL_SECONDS)
        return None

    def _exit_code_now(self, service: str) -> int | None:
        shown = self.run("ps", "-a", "--format", "{{.Service}} {{.State}} {{.ExitCode}}")
        for line in shown.stdout.splitlines():
            name, _, rest = line.partition(" ")
            state, _, code = rest.partition(" ")
            if name == service and state == "exited":
                return int(code)
        return None

    def psql(
        self, conninfo: str, sql: str, password: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        """Run ``psql`` inside the postgres container (``-w``: never prompt)."""
        flags = ["-e", f"PGPASSWORD={password}"] if password else []
        return self.run("exec", "-T", *flags, "postgres", "psql", "-w", "-Atc", sql, conninfo)


def _record(results: list[tuple[str, bool]], name: str, ok: bool) -> None:
    results.append((name, ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}")


def _docker(*args: str) -> subprocess.CompletedProcess[str]:
    """Run ``docker`` with ``args``; never raises on a non-zero exit."""
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=False)


def _secret_values(secrets_dir: Path) -> dict[str, str]:
    """Secret name -> value, for files long enough that finding one in a log means a leak."""
    return {
        p.name: p.read_text().strip()
        for p in secrets_dir.iterdir()
        if p.is_file() and p.stat().st_size > MIN_SECRET_LEN
    }


def _leaked(secrets_dir: Path, shown: str) -> list[str]:
    """Names of the secrets whose value appears in ``shown``."""
    return [name for name, value in _secret_values(secrets_dir).items() if value in shown]


def _checks(stack: Stack, secrets_dir: Path, results: list[tuple[str, bool]]) -> None:
    password = (secrets_dir / "role_password_api_role").read_text().strip()
    for service in ("migrate", "bootstrap-key"):
        _record(results, f"(a) {service} exits 0", stack.exit_code(service) == 0)
    no_tls = stack.psql(f"{PSQL_TARGET} sslmode=disable", "select 1", password)
    _record(
        results,
        "(b) TCP login without TLS rejected",
        no_tls.returncode != 0 and "no pg_hba.conf entry" in no_tls.stderr,
    )
    no_pw = stack.psql(f"{PSQL_TARGET} sslmode=require", "select 1")
    _record(results, "(c) TCP login without a password rejected", no_pw.returncode != 0)
    wrong = stack.psql(f"{PSQL_TARGET} sslmode=require", "select 1", "wrong-password")
    _record(results, "(d1) TLS login with a wrong password rejected", wrong.returncode != 0)
    good = stack.psql(f"{PSQL_TARGET} sslmode=require", "select current_user", password)
    _record(
        results,
        "(d2) TLS login as api_role with its password works",
        good.returncode == 0 and good.stdout.strip() == "api_role",
    )
    local = stack.run(
        "exec",
        "-T",
        "postgres",
        "psql",
        "-w",
        "-U",
        "api_role",
        "-d",
        "forecast_app",
        "-Atc",
        "select 1",
    )
    _record(results, "(e) local socket login as api_role needs a password", local.returncode != 0)
    keys = stack.run(
        "exec",
        "-T",
        "-u",
        "postgres",
        "postgres",
        "psql",
        "-U",
        "postgres",
        "-d",
        "forecast_app",
        "-Atc",
        "select count(*) from core.api_keys",
    )
    _record(
        results,
        "(f) admin and scheduler keys registered",
        keys.returncode == 0 and int(keys.stdout.strip() or 0) >= 2,
    )


def _get(client: httpx.Client, url: str) -> tuple[int, httpx.Headers]:
    """GET ``url`` without following redirects; (0, no headers) when the request fails."""
    try:
        response = client.get(url)
    except httpx.HTTPError:
        return 0, httpx.Headers()
    return response.status_code, response.headers


def _instances(client: httpx.Client, url: str) -> set[str]:
    """The distinct ``X-Peyto-Instance`` values seen over repeated requests to ``url``."""
    seen: set[str] = set()
    deadline = time.monotonic() + SPREAD_WAIT_SECONDS
    while time.monotonic() < deadline:
        for _ in range(SPREAD_ROUNDS):
            _, headers = _get(client, url)
            if "x-peyto-instance" in headers:
                seen.add(headers["x-peyto-instance"])
            if len(seen) >= REPLICAS:
                return seen
        time.sleep(POLL_SECONDS)
    return seen


def _published(stack: Stack) -> dict[str, set[str]]:
    """Service -> host addresses of its published ports (services without any are absent)."""
    shown = stack.run("ps", "--format", "json")
    found: dict[str, set[str]] = {}
    for line in shown.stdout.splitlines():
        row = json.loads(line)
        for port in row.get("Publishers") or []:
            if port.get("PublishedPort"):
                found.setdefault(row["Service"], set()).add(port.get("URL", ""))
    return found


def _front_door_checks(stack: Stack, secrets_dir: Path, results: list[tuple[str, bool]]) -> None:
    ca = secrets_dir / "ca.crt"
    _record(
        results,
        "(g2) only caddy publishes host ports, on 127.0.0.1",
        _published(stack) == {"caddy": {"127.0.0.1"}},
    )
    with _resolve_public_host(), _client(ca) as client:
        for name, url, wanted in (
            ("(h1) console through caddy, no login: redirect", f"{FRONT_DOOR}/", 302),
            ("(h2) api /healthz through caddy, no SSO", f"{FRONT_DOOR}/healthz", 200),
            ("(h3) mlflow through caddy, no login: redirect", f"{MLFLOW_DOOR}/health", 302),
            ("(h4) serve through caddy (no key: 401)", f"{FRONT_DOOR}/v1/online/features", 401),
        ):
            status, _ = _get(client, url)
            _record(results, f"{name} answers {wanted}", status == wanted)
        api_ids = _instances(client, f"{FRONT_DOOR}/healthz")
        print(f"      api instances: {sorted(api_ids)}")
        _record(results, f"(h5) api: {REPLICAS} distinct instances behind caddy", len(api_ids) == 2)
        serve_ids = _instances(client, f"{FRONT_DOOR}/v1/online/features")
        print(f"      serve instances: {sorted(serve_ids)}")
        _record(
            results, f"(h6) serve: {REPLICAS} distinct instances behind caddy", len(serve_ids) == 2
        )
        _record(
            results, "(h7) api and serve replicas are different containers", not api_ids & serve_ids
        )
    _sso_checks(stack, secrets_dir, results)
    _artifact_checks(stack, secrets_dir, results)
    _failover_checks(stack, ca, results)


@contextlib.contextmanager
def _resolve_public_host() -> Iterator[None]:
    """Make ``peyto.localhost`` resolve to this machine, where caddy publishes its ports."""
    real = socket.getaddrinfo

    def patched(host: Any, *args: Any, **kwargs: Any) -> Any:
        return real("127.0.0.1" if host == PUBLIC_HOST else host, *args, **kwargs)

    socket.getaddrinfo = patched
    try:
        yield
    finally:
        socket.getaddrinfo = real


def _client(ca: Path) -> httpx.Client:
    context = ssl.create_default_context(cafile=str(ca))
    context.verify_flags |= ssl.VERIFY_X509_STRICT  # the local CA must pass a strict verifier
    return httpx.Client(verify=context, timeout=HTTP_TIMEOUT)


def _login(client: httpx.Client, secrets_dir: Path, user: str, path: str = "/") -> httpx.Response:
    """Open a console URL, follow the redirects to Dex, post the demo user's password."""
    page = client.get(f"{FRONT_DOOR}{path}", follow_redirects=True)
    action = FORM_ACTION_RE.search(page.text)
    if action is None:
        return page  # not a login form: the caller's assertions will fail on it
    password = (secrets_dir / f"demo_password_{user}").read_text().strip()
    form = {"login": f"{user}@{PUBLIC_HOST}", "password": password}
    return client.post(page.url.join(action.group(1).replace("&amp;", "&")), data=form,
                       follow_redirects=True)  # fmt: skip


def _shown_identity(response: httpx.Response) -> str:
    found = ROLE_RE.search(response.text)
    return " ".join(found.group(1).replace("&middot;", "-").split()) if found else ""


def _sso_checks(stack: Stack, secrets_dir: Path, results: list[tuple[str, bool]]) -> None:
    """(j) The console and MLflow need a Dex login; roles come from the Dex groups."""
    ca = secrets_dir / "ca.crt"
    with _resolve_public_host(), _client(ca) as anonymous:
        first = anonymous.get(f"{FRONT_DOOR}/")
        where = first.headers.get("location", "")
        _record(
            results,
            "(j1) unauthenticated console request is redirected to the Dex login",
            first.status_code == 302 and "/dex/auth?" in where,
        )
        landed = anonymous.get(f"{FRONT_DOOR}/", follow_redirects=True)
        _record(
            results,
            "(j2) following the redirects ends at the Dex login form",
            landed.status_code == 200 and "/dex/" in str(landed.url) and "password" in landed.text,
        )
        forged = anonymous.get(f"{FRONT_DOOR}/", headers=FORGED)
        _record(
            results,
            "(j3) forged identity headers without a login still redirect",
            forged.status_code == 302 and "mallory" not in forged.text,
        )
        mlflow = anonymous.get(f"{MLFLOW_DOOR}/")
        _record(
            results,
            "(j4) MLflow without a login redirects to the same login",
            mlflow.status_code == 302 and "/dex/auth?" in mlflow.headers.get("location", ""),
        )
        auth = anonymous.get(f"{FRONT_DOOR}/oauth2/auth")
        _record(results, "(j5) /oauth2/auth without a cookie answers 401", auth.status_code == 401)
    for user, _group in _demo_users():
        with _resolve_public_host(), _client(ca) as session:
            done = _login(session, secrets_dir, user)
            shown = _shown_identity(done)
            print(f"      {user}: {done.status_code} shows {shown!r}")
            _record(
                results,
                f"(j6) {user}: scripted login reaches the console as role {user}",
                done.status_code == 200 and shown == f"{user}@{PUBLIC_HOST} - {user}",
            )
            if user == "viewer":
                _viewer_session_checks(session, results)
    _return_url_check(secrets_dir, results)
    _forged_console_check(stack, results)
    _sso_secret_checks(stack, secrets_dir, results)


# Runs in the api container (on the network of the console, without the proxy secret): a forged
# admin identity sent straight to console:8002, with no secret and with a wrong one.
FORGED_PROBE = """
import json, urllib.error, urllib.request

def status(extra):
    headers = {
        "X-Auth-Request-User": "mallory", "X-Auth-Request-Email": "mallory@peyto.localhost",
        "X-Auth-Request-Groups": "peyto-admin", **extra,
    }
    request = urllib.request.Request("http://console:8002/time", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, "mallory" in response.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, "mallory" in exc.read().decode()

print(json.dumps({"none": status({}), "wrong": status({"X-Peyto-Proxy-Secret": "guess"})}))
"""


def _forged_console_check(stack: Stack, results: list[tuple[str, bool]]) -> None:
    """(j13) Another container cannot sign in as admin by sending the identity headers itself."""
    done = stack.run("exec", "-T", "api", "python", "-c", FORGED_PROBE)
    try:
        seen = json.loads(done.stdout)
    except ValueError:
        seen = {}
    print(f"      forged headers straight to console:8002 from the api container: {seen}")
    _record(
        results,
        "(j13) forged identity headers sent to the console directly, without the secret: refused",
        seen.get("none") == [403, False] and seen.get("wrong") == [403, False],
    )


def _return_url_check(secrets_dir: Path, results: list[tuple[str, bool]]) -> None:
    """(j10) After the login the browser is back on the exact URL it asked for."""
    wanted = f"{FRONT_DOOR}/time?a=1&b=2"
    with _resolve_public_host(), _client(secrets_dir / "ca.crt") as session:
        done = _login(session, secrets_dir, "viewer", "/time?a=1&b=2")
        print(f"      returned to {done.url}")
        _record(
            results,
            "(j10) a query string with & survives the login round trip",
            done.status_code == 200 and str(done.url) == wanted,
        )


def _demo_users() -> tuple[tuple[str, str], ...]:
    from make_secrets import DEMO_USERS

    return DEMO_USERS


def _viewer_session_checks(session: httpx.Client, results: list[tuple[str, bool]]) -> None:
    again = session.get(f"{FRONT_DOOR}/time", headers=FORGED)
    shown = _shown_identity(again)
    _record(
        results,
        "(j7) a viewer who forges X-Auth-Request-* headers is still a viewer",
        again.status_code == 200 and shown.endswith("- viewer") and "mallory" not in again.text,
    )
    page = session.get(f"{MLFLOW_DOOR}/", follow_redirects=True)
    _record(
        results,
        "(j8) the same login opens MLflow",
        page.status_code == 200
        and "/oauth2/" not in str(page.url)
        and "mlflow" in page.text.lower(),
    )
    rest = session.post(
        f"{MLFLOW_DOOR}/api/2.0/mlflow/experiments/search",
        json={"max_results": 5},
        headers={"Origin": FRONT_DOOR},
    )
    _record(
        results,
        "(j11) MLflow REST (POST, browser origin) works behind the login under /mlflow",
        rest.status_code == 200 and "experiments" in rest.json(),
    )
    script = re.search(r'src="(static-files/[^"]+\.js)"', page.text)
    asset = session.get(f"{MLFLOW_DOOR}/{script.group(1)}") if script else None
    _record(
        results,
        "(j12) MLflow serves its health check and UI script under the prefix",
        session.get(f"{MLFLOW_DOOR}/health").status_code == 200
        and asset is not None
        and asset.status_code == 200,
    )


def _sso_secret_checks(stack: Stack, secrets_dir: Path, results: list[tuple[str, bool]]) -> None:
    """(j9) No secret value in the SSO containers' command, environment or logs."""
    count, shown = _inspect_text(stack, SSO_SERVICES)
    _record(
        results,
        "(j9) no secret value in the dex and oauth2-proxy command, environment or logs",
        count == len(SSO_SERVICES) and not _leaked(secrets_dir, shown),
    )


def _inspect_text(stack: Stack, services: Sequence[str]) -> tuple[int, str]:
    """(containers found, ``docker inspect`` plus logs of every container of ``services``)."""
    ids = [i for s in services for i in stack.run("ps", "-a", "-q", s).stdout.split()]
    inspected = _docker("inspect", *ids).stdout
    logs = stack.run("logs", "--no-color", *services)
    return len(ids), inspected + logs.stdout + logs.stderr


def _bucket_listing(stack: Stack) -> str:
    """Object keys in the MinIO ``mlflow`` bucket, listed with ``mc`` in a one-off container."""
    script = (
        'export MC_HOST_local="http://$(cat /run/secrets/minio_root_user):'
        '$(cat /run/secrets/minio_root_password)@minio:9000"; mc ls --recursive local/mlflow'
    )
    done = stack.run(
        "run", "--rm", "--no-deps", "-T", "--entrypoint", "sh", "minio-init", "-c", script
    )
    return done.stdout


def _artifact_checks(stack: Stack, secrets_dir: Path, results: list[tuple[str, bool]]) -> None:
    """(k) Artifacts travel through MLflow into MinIO; no storage or database secret leaks."""
    probe = stack.run("exec", "-T", "worker-exp", "python", "-", stdin=PROBE.read_text())
    last = probe.stdout.strip().splitlines()[-1:] or [""]
    print(f"      probe: {last[0]!r}")
    _record(
        results,
        "(k1) a model registered from a worker with no storage credentials loads back",
        probe.returncode == 0 and last[0].startswith("registered "),
    )
    listing = _bucket_listing(stack)
    _record(
        results,
        "(k2) the model's artifacts exist in the MinIO mlflow bucket",
        "/artifacts/model/MLmodel" in listing and "/artifacts/model/python_model.pkl" in listing,
    )
    minio_ids = stack.run("ps", "-q", "minio").stdout.split()
    ports = _docker(
        "inspect", "-f",
        "{{json .NetworkSettings.Ports}}|{{json .HostConfig.PortBindings}}", *minio_ids,
    ).stdout.strip()  # fmt: skip
    networks = _docker(
        "inspect", "-f",
        "{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}", *minio_ids,
    ).stdout.split()  # fmt: skip
    _record(
        results,
        "(k3) minio has no host port and is only on the data network",
        len(minio_ids) == 1 and ports == "{}|{}" and networks == [f"{PROJECT}_data"],
    )
    _storage_scope_checks(stack, results)
    _secret_leak_checks(stack, secrets_dir, results)


SCOPE_SCRIPT = (
    'export MC_HOST_ml="http://$(cat /run/secrets/minio_mlflow_user):'
    '$(cat /run/secrets/minio_mlflow_password)@minio:9000"; '
    "mc ls ml/mlflow >/dev/null 2>&1 && echo bucket=ok; "
    "mc mb ml/other-bucket >/dev/null 2>&1 || echo mb=denied; "
    "mc admin user list ml >/dev/null 2>&1 || echo admin=denied"
)


def _storage_scope_checks(stack: Stack, results: list[tuple[str, bool]]) -> None:
    """(k7, k8) MLflow's MinIO login is limited to its bucket, and MLflow lacks the root login."""
    done = stack.run(
        "run", "--rm", "--no-deps", "-T", "--entrypoint", "sh", "minio-init", "-c", SCOPE_SCRIPT
    )
    seen = set(done.stdout.split())
    print(f"      mlflow login: {sorted(seen)}")
    _record(
        results,
        "(k7) the MinIO login MLflow uses reads its bucket but cannot create buckets or administer",
        seen == {"bucket=ok", "mb=denied", "admin=denied"},
    )
    listing = stack.run("exec", "-T", "mlflow", "ls", "/run/secrets").stdout.split()
    _record(
        results,
        "(k8) the mlflow container holds no MinIO root credential",
        "minio_aws_credentials" in listing
        and not {"minio_root_user", "minio_root_password"} & set(listing),
    )


def _secret_leak_checks(stack: Stack, secrets_dir: Path, results: list[tuple[str, bool]]) -> None:
    """(k4-k6) No secret file's value in the config, process list or logs where it must not be."""
    secret_values = _secret_values(secrets_dir)
    count, shown = _inspect_text(stack, STORAGE_SERVICES)
    _record(
        results,
        "(k4) no secret value in the mlflow and minio command, environment or logs",
        count == len(STORAGE_SERVICES) and not _leaked(secrets_dir, shown),
    )
    processes = stack.run(
        "exec", "-T", "mlflow", "sh", "-c", "cat /proc/[0-9]*/cmdline | tr '\\0' ' '"
    ).stdout
    _record(
        results,
        "(k5) no secret value in the mlflow process list (ps)",
        "mlflow server" in processes and not _leaked(secrets_dir, processes),
    )
    count, shown = _inspect_text(stack, CLIENT_SERVICES)
    minio_values = [secret_values[name] for name in MINIO_SECRETS]
    env_names = re.findall(r'"(?:AWS|MINIO)[A-Z_0-9]*=', shown)
    _record(
        results,
        "(k6) api and worker hold no MinIO credential and no AWS variable",
        count >= len(CLIENT_SERVICES)
        and not env_names
        and not any(value in shown for value in minio_values),
    )


def _failover_checks(stack: Stack, ca: Path, results: list[tuple[str, bool]]) -> None:
    """(i) Kill one replica: every request still succeeds, answered by the survivor only."""
    for service, path, wanted in (
        ("api", "/healthz", 200),
        ("serve", "/v1/online/features", 401),
    ):
        ids = stack.run("ps", "-q", service).stdout.split()
        if len(ids) != REPLICAS:
            _record(results, f"(i) {service}: replicas found to kill", False)
            continue
        victim, survivor = ids
        survivor_host = _docker("inspect", "-f", "{{.Config.Hostname}}", survivor).stdout.strip()
        _docker("kill", victim)
        seen: set[str] = set()
        statuses: list[int] = []
        with _resolve_public_host(), _client(ca) as client:
            for _ in range(FAILOVER_REQUESTS):
                status, headers = _get(client, f"{FRONT_DOOR}{path}")
                statuses.append(status)
                seen.add(headers.get("x-peyto-instance", "-"))
        print(f"      {service} after the kill: {sorted(set(statuses))}, {sorted(seen)}")
        _record(
            results,
            f"(i) {service}: one replica killed, every request still {wanted} from the survivor",
            set(statuses) == {wanted} and seen == {survivor_host},
        )


@contextlib.contextmanager
def scratch_dir(prefix: str, keep: bool) -> Iterator[Path]:
    """A private working directory for the generated secrets.

    Removed on exit, except with ``keep``: the stack stays up and still mounts its secret files,
    so the directory (and the path, printed here) must survive.
    """
    if not keep:
        with tempfile.TemporaryDirectory(prefix=prefix) as tmp:
            yield Path(tmp)
        return
    path = Path(tempfile.mkdtemp(prefix=prefix))  # mode 0700
    print(f"--keep: the stack's secrets stay in {path} (delete it when you are done)")
    yield path


def main(argv: Sequence[str] | None = None) -> int:
    """Run the live check; returns 0 when every check passes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--keep", action="store_true", help="leave the stack up afterwards")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from make_secrets import make_secrets

    results: list[tuple[str, bool]] = []
    with scratch_dir("peyto-cloudcheck-", args.keep) as tmp:
        secrets_dir = tmp / "secrets"
        make_secrets(secrets_dir, https_port=int(HTTPS_PORT))
        stack = Stack(secrets_dir)
        try:
            up = stack.run("up", "-d", "--build", *SERVICES)
            if up.returncode != 0:
                print(up.stderr[-3000:], file=sys.stderr)
                _record(results, "stack starts", False)
            else:
                _checks(stack, secrets_dir, results)
                _front_door_checks(stack, secrets_dir, results)
            logs = stack.run("logs", "--no-color", "migrate", "bootstrap-key")
            shown = logs.stdout + logs.stderr
            _record(
                results,
                "no secret value appears in the one-shot logs",
                not _leaked(secrets_dir, shown),
            )
        finally:
            if not args.keep:
                stack.run("down", "-v", "--remove-orphans")
    failed = [name for name, ok in results if not ok]
    print(f"{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
