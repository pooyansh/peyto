"""Compose environment-sourced secrets reach the container as files, never as env or mounts."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

MIN_COMPOSE = (2, 24, 4)  # `!override` and environment-sourced secrets
COMPOSE = """\
services:
  probe:
    image: busybox:1.36
    command: ["sh", "-c", "stat -c '%u %a' /run/secrets/key; cat /run/secrets/dsn"]
    secrets:
      - dsn
      - source: key
        uid: "999"
        mode: 0400
secrets:
  dsn:
    environment: PEYTO_SECRET_DSN
  key:
    environment: PEYTO_SECRET_KEY
"""


def _compose_version() -> tuple[int, ...] | None:
    if shutil.which("docker") is None:
        return None
    probe = subprocess.run(
        ["docker", "compose", "version", "--short"], capture_output=True, text=True, check=False
    )
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", probe.stdout)
    return tuple(int(part) for part in match.groups()) if match else None


_VERSION = _compose_version()
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        _VERSION is None or _VERSION < MIN_COMPOSE, reason="docker compose >= 2.24.4 needed"
    ),
]


def _compose(folder: Path, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    # The test controls every PEYTO_SECRET_* variable, so none leaks in from the parent shell.
    base = {k: v for k, v in os.environ.items() if not k.startswith("PEYTO_SECRET_")}
    return subprocess.run(
        ["docker", "compose", "-p", "peyto-envsec", "-f", str(folder / "c.yaml"), *args],
        env={**base, **env},
        capture_output=True,
        text=True,
        check=False,
    )


def test_values_arrive_as_files_with_uid_and_mode_and_stay_out_of_inspect(tmp_path: Path) -> None:
    (tmp_path / "c.yaml").write_text(COMPOSE)
    env = {"PEYTO_SECRET_DSN": "postgresql://fake-value", "PEYTO_SECRET_KEY": "fake-key"}
    try:
        done = _compose(tmp_path, env, "run", "--name", "peyto-envsec-probe", "probe")
        assert done.returncode == 0, done.stderr
        assert done.stdout.splitlines()[-2:] == ["999 400", "postgresql://fake-value"]
        inspect = subprocess.run(
            ["docker", "inspect", "peyto-envsec-probe"], capture_output=True, text=True, check=True
        ).stdout
        assert "fake-value" not in inspect and "fake-key" not in inspect
        assert json.loads(inspect)[0]["HostConfig"]["Binds"] in (None, [])
    finally:
        subprocess.run(
            ["docker", "rm", "-f", "peyto-envsec-probe"], capture_output=True, check=False
        )
        _compose(tmp_path, {}, "down", "-v")


def test_an_unset_variable_stops_up_with_a_clear_error(tmp_path: Path) -> None:
    (tmp_path / "c.yaml").write_text(COMPOSE)
    try:
        done = _compose(tmp_path, {"PEYTO_SECRET_DSN": "x"}, "up", "--abort-on-container-exit")
        assert done.returncode != 0
        assert 'environment variable "PEYTO_SECRET_KEY"' in done.stderr
    finally:
        _compose(tmp_path, {}, "down", "-v")
