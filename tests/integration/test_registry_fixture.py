"""The local registry fixture: an image pushed to it comes back by digest."""

from __future__ import annotations

import re
import subprocess

import pytest
from registry_fixture import local_registry  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.docker_build]

SOURCE_IMAGE = "alpine:3.22"
DIGEST_LINE = re.compile(r"digest: (sha256:[0-9a-f]{64})")


def _docker(*args: str) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True, check=False)
    assert done.returncode == 0, f"docker {' '.join(args)}: {done.stderr}"
    return done.stdout


def test_push_and_pull_by_digest(local_registry: str) -> None:  # noqa: F811
    tag = f"{local_registry}/peyto/registry-check:t1"
    _docker("pull", "-q", SOURCE_IMAGE)
    _docker("tag", SOURCE_IMAGE, tag)

    pushed = _docker("push", tag)
    match = DIGEST_LINE.search(pushed)
    assert match is not None, pushed
    ref = f"{local_registry}/peyto/registry-check@{match[1]}"
    _docker("rmi", tag)

    _docker("pull", "-q", ref)
    _docker("rmi", ref)
