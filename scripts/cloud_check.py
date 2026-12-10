"""Live check of the cloud overlay's database layer (compose.cloud.yaml).

Generates throw-away secrets, starts only the three databases plus ``migrate`` and
``bootstrap-key`` under the project ``peyto-cloudcheck``, asserts what the overlay promises,
then removes everything (``down -v``)::

    uv run python scripts/cloud_check.py [--keep]

Checks: (a) migrate and bootstrap-key exit 0; (b) a TCP login without TLS is rejected even with
the right password; (c) a TCP login without a password is rejected; (d) ``sslmode=require`` with
the right password works for api_role (and a wrong password fails); (e) the local socket needs a
password for roles other than ``postgres``; (f) both API keys were registered. Needs Docker and
Compose >= 2.24.4. Exits 0 when every check passes. Passwords are never printed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PROJECT = "peyto-cloudcheck"
SERVICES = ("postgres", "feast-db", "marquez-db", "migrate", "bootstrap-key")
MIN_SECRET_LEN = 8
WAIT_SECONDS = 120.0
POLL_SECONDS = 2.0
PSQL_TARGET = "host=postgres dbname=forecast_app user=api_role"

__all__ = ["main"]


class Stack:
    """A thin wrapper around ``docker compose`` for the check project."""

    def __init__(self, secrets_dir: Path) -> None:
        self.env = {**os.environ, "PEYTO_SECRETS_HOST_DIR": str(secrets_dir)}
        self.base = [
            "docker",
            "compose",
            "-p",
            PROJECT,
            "-f",
            "compose.yaml",
            "-f",
            "compose.cloud.yaml",
        ]

    def run(
        self, *args: str, extra_env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        """Run ``docker compose`` with ``args``; never raises on a non-zero exit."""
        env = {**self.env, **(extra_env or {})}
        return subprocess.run(
            [*self.base, *args],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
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


def _secret_files(secrets_dir: Path) -> list[Path]:
    """Secret files long enough that finding one in a log means a leak."""
    return [p for p in secrets_dir.iterdir() if p.is_file() and p.stat().st_size > MIN_SECRET_LEN]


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


def main(argv: Sequence[str] | None = None) -> int:
    """Run the live check; returns 0 when every check passes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--keep", action="store_true", help="leave the stack up afterwards")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from make_secrets import make_secrets

    results: list[tuple[str, bool]] = []
    with tempfile.TemporaryDirectory(prefix="peyto-cloudcheck-") as tmp:
        secrets_dir = Path(tmp) / "secrets"
        make_secrets(secrets_dir)
        stack = Stack(secrets_dir)
        try:
            up = stack.run("up", "-d", "--build", *SERVICES)
            if up.returncode != 0:
                print(up.stderr[-3000:], file=sys.stderr)
                _record(results, "stack starts", False)
            else:
                _checks(stack, secrets_dir, results)
            logs = stack.run("logs", "--no-color", "migrate", "bootstrap-key")
            shown = logs.stdout + logs.stderr
            leaked = [p.name for p in _secret_files(secrets_dir) if p.read_text().strip() in shown]
            _record(results, "no secret value appears in the one-shot logs", not leaked)
        finally:
            if not args.keep:
                stack.run("down", "-v", "--remove-orphans")
    failed = [name for name, ok in results if not ok]
    print(f"{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
