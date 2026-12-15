"""Host-side operations of a showcase run: loading data, building images, reading the database.

Everything that needs Docker or a subprocess lives here, behind the :class:`Ops` protocol, so the
driver in :mod:`showcase.run` can be tested with a fake.
"""

from __future__ import annotations

import csv
import io
import json
import os
import shlex
import subprocess
import time
import uuid
from pathlib import Path
from typing import Protocol

from scripts.compose_smoke import REPO_ROOT, compose
from showcase.results import HorizonRow, ImageRecord

__all__ = ["DockerOps", "Ops", "OpsError", "image_commands"]

REGISTRY = "localhost:5050"
BASE_REPOSITORY = f"{REGISTRY}/peyto/base"
MODEL_REPOSITORY = f"{REGISTRY}/peyto/models"
FEATURES_DSN = "postgresql://feature_loader@feast-db:5432/peyto_features"
CONTAINER_FILE = "/tmp/m5_observations.parquet"
PLUGIN_PACKAGE = "showcase/plugins/peyto-mlforecast"
PLUGIN = "mlf_gbm"
_BY_H_SQL = (
    "SELECT h, count(*), sum(abs_err) / nullif(sum(abs(y)), 0), avg(abs_err)"
    " FROM forecast.backtest_cells WHERE job_id = '{job}' AND scored = 'candidate'"
    " AND attempt = (SELECT max(attempt) FROM core.runs WHERE job_id = '{job}')"
    " GROUP BY h ORDER BY h"
)
LONG_TIMEOUT_SECONDS = 1800.0  # compose cp of the data file and the peyto-load exec
_RUN_SQL = "SELECT id FROM core.runs WHERE job_id = '{job}' ORDER BY attempt DESC LIMIT 1"


class OpsError(RuntimeError):
    """A host command failed."""


def _compose_long(project: str, *args: str) -> subprocess.CompletedProcess[str]:
    """``compose`` with a long timeout; a timeout becomes :class:`OpsError`."""
    cmd = ["docker", "compose", "-p", project, "--profile", "serve", *args]
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, check=False, cwd=REPO_ROOT,
            timeout=LONG_TIMEOUT_SECONDS,
        )  # fmt: skip
    except subprocess.TimeoutExpired as exc:
        raise OpsError(
            f"{shlex.join(cmd[:7])} timed out after {LONG_TIMEOUT_SECONDS:.0f}s"
        ) from exc


class Ops(Protocol):
    """What the driver needs from the host."""

    def load_observations(self, parquet: Path, loaded_at: str) -> None:
        """Load ``parquet`` into the feature store (``loaded_at`` is an ISO-8601 UTC time)."""
        ...

    def build_images(self, admin_key: str) -> list[ImageRecord]:
        """Build the base and model images of the mlforecast plugin; return the model image."""
        ...

    def run_id(self, job_id: str) -> str:
        """The ``core.runs`` id of the latest attempt of a job."""
        ...

    def backtest_by_h(self, job_id: str) -> list[HorizonRow]:
        """The candidate's backtest accuracy per step ahead."""
        ...


def image_commands(venv: Path, base_ref: str | None, key_file: Path, api: str) -> list[list[str]]:
    """The commands that build the plugin image, in order (the base ref fills in after step 3).

    Args:
        venv: Directory of the virtual environment that holds peyto and the plugin.
        base_ref: The base image reference once known, else a placeholder.
        key_file: A file holding an admin API key.
        api: The API base URL the image is recorded with.
    """
    python = str(venv / "bin" / "python")
    peyto_model = str(venv / "bin" / "peyto-model")
    return [
        ["uv", "venv", "-q", "--clear", str(venv), "--python", "3.12"],
        # The plugin is not an editable install: the image lock finds a plugin's distribution
        # through its installed files, which an editable (src layout) install does not list.
        ["uv", "pip", "install", "-q", "-p", python, "-e", ".[images]", PLUGIN_PACKAGE],
        [peyto_model, "base", "build", "--repository", BASE_REPOSITORY],
        [
            peyto_model, "image", "build", "--plugin", PLUGIN, "--repository", MODEL_REPOSITORY,
            "--base", base_ref or "<base ref printed by the step above>",
            "--api", api, "--key-file", str(key_file),
        ],
    ]  # fmt: skip


class DockerOps:
    """:class:`Ops` over ``docker compose`` and the host's ``uv`` and ``docker``."""

    def __init__(self, project: str, api_url: str, work_dir: Path) -> None:
        self.project = project
        self.api_url = api_url
        self.work_dir = work_dir

    def _exec(self, service: str, *args: str) -> str:
        done = compose(self.project, "exec", "-T", service, *args)
        if done.returncode != 0:
            raise OpsError(f"compose exec {service} {args[0]} failed: {done.stderr.strip()[-400:]}")
        return done.stdout

    def _psql(self, sql: str) -> list[list[str]]:
        out = self._exec(
            "postgres", "psql", "-U", "postgres", "-d", "forecast_app", "-tA", "-F", ",", "-c", sql
        )
        return list(csv.reader(io.StringIO(out.strip()))) if out.strip() else []

    def load_observations(self, parquet: Path, loaded_at: str) -> None:
        """Copy the file into the api container and run ``peyto-load`` there (Feast target)."""
        copied = _compose_long(self.project, "cp", str(parquet), f"api:{CONTAINER_FILE}")
        if copied.returncode != 0:
            raise OpsError(f"compose cp failed: {copied.stderr.strip()[-400:]}")
        print(f"peyto-load: {parquet} -> api:{CONTAINER_FILE}", flush=True)
        done = _compose_long(
            self.project, "exec", "-T",
            "-e", f"PEYTO_FEATURES_LOADER_DSN={FEATURES_DSN}", "-e", "PEYTO_FEATURE_SOURCE=feast",
            "api", "peyto-load", "--dataset", "target_values", "--file", CONTAINER_FILE,
            "--loaded-at", loaded_at,
        )  # fmt: skip
        if done.returncode != 0:
            raise OpsError(f"peyto-load failed: {(done.stderr or done.stdout).strip()[-400:]}")
        print(done.stdout.strip(), flush=True)

    def build_images(self, admin_key: str) -> list[ImageRecord]:
        """Build the base image and ``mlf_gbm``'s image into the local registry."""
        self.work_dir.mkdir(parents=True, exist_ok=True)
        key_file = self.work_dir / "admin.key"
        fd = os.open(key_file, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(admin_key)
        key_file.chmod(0o600)  # the mode of a file that already existed is not changed by open
        try:
            return self._build(key_file)
        finally:
            key_file.unlink(missing_ok=True)

    def _build(self, key_file: Path) -> list[ImageRecord]:
        venv = self.work_dir / "imgvenv"
        started = time.monotonic()
        base_ref: str | None = None
        model_ref = ""
        for command in image_commands(venv, None, key_file, self.api_url):
            if base_ref is not None and "image" in command:
                command[command.index("--base") + 1] = base_ref
            print("+ " + shlex.join(command), flush=True)
            done = subprocess.run(
                command, stdout=subprocess.PIPE, text=True, check=False, cwd=REPO_ROOT
            )  # stderr shows
            if done.returncode != 0:
                raise OpsError(f"{shlex.join(command[:3])} failed (exit {done.returncode})")
            lines = done.stdout.strip().splitlines()
            if "base" in command or "image" in command:
                if not lines:
                    raise OpsError(f"{shlex.join(command[:3])} printed no image reference")
                if "base" in command:
                    base_ref = lines[-1]
                else:
                    model_ref = lines[-1]
        elapsed = time.monotonic() - started
        return [
            ImageRecord(
                plugin=PLUGIN, ref=model_ref, size_bytes=self._image_size(model_ref),
                build_seconds=elapsed,
            )
        ]  # fmt: skip

    @staticmethod
    def _image_size(ref: str) -> int | None:
        done = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{json .Size}}", ref],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        return int(json.loads(done.stdout)) if done.returncode == 0 else None

    def run_id(self, job_id: str) -> str:
        """Look the run up in Postgres: the API has no job-to-run route."""
        rows = self._psql(_RUN_SQL.format(job=uuid.UUID(job_id)))
        if not rows:
            raise OpsError(f"job {job_id} has no run yet")
        return rows[0][0]

    def backtest_by_h(self, job_id: str) -> list[HorizonRow]:
        """Aggregate the stored backtest cells per ``h`` (the API only has the overall metrics)."""
        rows = self._psql(_BY_H_SQL.format(job=uuid.UUID(job_id)))
        return [
            HorizonRow(h=int(h), n_cells=int(n), wape=_maybe(wape), mae=_maybe(mae))
            for h, n, wape, mae in rows
        ]


def _maybe(text: str) -> float | None:
    return float(text) if text else None
