"""``peyto-model``: build a base image and a model image for a plugin the platform cannot run.

The fixture plugin ``needs_extra_dep`` imports ``texttable``, which the platform environment does
not have. It is installed into a throwaway venv, ``peyto-model`` runs from that venv (so it sees
the plugin's dependency closure), builds and pushes both images to a local registry, and records
the image through a real API on the test database.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest
import uvicorn
from api_fixtures import api_dsn, api_settings, make_key  # noqa: F401
from registry_fixture import local_registry  # noqa: F401

from peyto.api.app import create_app
from peyto.api.settings import ApiSettings
from peyto.executor.port import ImageRef
from peyto.images.process import SubprocessRunner
from peyto.images.sandbox import sandbox_command
from peyto.images.smoke import smoke_run
from peyto.registry import FilesystemRegistry

pytestmark = [pytest.mark.integration, pytest.mark.docker_build]

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PLUGIN = ROOT / "tests" / "fixtures" / "plugins" / "needs_extra_dep"
PLUGIN = "needs_extra_dep"
EXTRA_DEP = "texttable"
Db = dict[str, psycopg.Connection[Any]]
SERVER_START_SECONDS = 30


def _run(argv: list[str], **kwargs: Any) -> str:
    done = subprocess.run(argv, capture_output=True, text=True, check=False, **kwargs)
    assert done.returncode == 0, f"{' '.join(argv)}\n{done.stdout}\n{done.stderr}"
    return done.stdout


@pytest.fixture
def api_url(db: Db, api_settings: ApiSettings, tmp_path: Path) -> Iterator[tuple[str, Path]]:  # noqa: F811
    """A real API on the test database, served on a local port, and an admin key file."""
    app = create_app(api_settings, registry=FilesystemRegistry(api_settings.registry_root or ""))
    db["super"].execute("DELETE FROM core.model_images")
    key_file = tmp_path / "admin.key"
    key_file.write_text(make_key(db["api"], "ci", ["admin"]), encoding="utf-8")
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + SERVER_START_SECONDS
    while not server.started:
        assert time.monotonic() < deadline, "the API did not start"
        time.sleep(0.1)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}", key_file
    finally:
        server.should_exit = True
        thread.join(timeout=SERVER_START_SECONDS)
        db["super"].execute("DELETE FROM core.model_images")


@pytest.fixture
def plugin_venv(tmp_path: Path) -> Path:
    """A venv with peyto and the fixture plugin (and so ``texttable``)."""
    venv = tmp_path / "venv"
    _run(["uv", "venv", "-q", str(venv)])
    python = venv / "bin" / "python"
    _run(["uv", "pip", "install", "-q", "-p", str(python), f"{ROOT}[images]", str(FIXTURE_PLUGIN)])
    return venv


def test_build_needs_extra_dep_image_and_fit_in_it(
    local_registry: str,  # noqa: F811
    api_url: tuple[str, Path],
    plugin_venv: Path,
    tmp_path: Path,
    db: Db,
) -> None:
    api, key_file = api_url
    cli = str(plugin_venv / "bin" / "peyto-model")

    base = _run([cli, "base", "build", "--repository", f"{local_registry}/peyto/base"], cwd=ROOT)
    base_ref = base.strip().splitlines()[-1]
    ImageRef.parse(base_ref)

    build = [cli, "image", "build", "--plugin", PLUGIN, "--base", base_ref]
    build += ["--repository", f"{local_registry}/peyto/models", "--api", api]
    build += ["--key-file", str(key_file)]
    built = _run(build)
    ref = ImageRef.parse(built.strip().splitlines()[-1])

    row = (
        db["super"]
        .execute(
            "SELECT plugin, plugin_version, conformance, requirements, ref"
            " FROM core.model_images WHERE plugin = %s",
            (PLUGIN,),
        )
        .fetchone()
    )
    assert row is not None
    assert row[:3] == (PLUGIN, "0.1.0", "passed")
    assert any(r.startswith(f"{EXTRA_DEP}==") for r in row[3])
    assert row[4] == str(ref)

    described = json.loads(_run(sandbox_command(ref, ["describe", "--plugin", PLUGIN])[:]))
    assert described["name"] == PLUGIN

    runner = SubprocessRunner()
    requirements = smoke_run(runner, ref, described, params={}, workdir=tmp_path / "again")
    assert requirements is not None and f"{EXTRA_DEP}==1.7.0" in requirements

    # The platform environment still cannot import the plugin's dependency.
    missing = subprocess.run([sys.executable, "-c", f"import {EXTRA_DEP}"], capture_output=True)
    assert missing.returncode != 0
