"""A throwaway OCI registry (``registry:2``) for tests that push and pull model images.

Import the fixture in a test module: ``from registry_fixture import local_registry  # noqa: F401``.
Docker treats ``127.0.0.1:<port>`` registries as insecure, so plain HTTP works.
"""

from __future__ import annotations

import socket
import time
import urllib.error
import urllib.request
from collections.abc import Iterator

import pytest
from testcontainers.core.container import DockerContainer

__all__ = ["local_registry"]

REGISTRY_IMAGE = (
    "registry:2@sha256:a3d8aaa63ed8681a604f1dea0aa03f100d5895b6a58ace528858a7b332415373"
)
REGISTRY_PORT = 5000
STARTUP_SECONDS = 30


def _wait_until_ready(host: str, port: int) -> None:
    deadline = time.monotonic() + STARTUP_SECONDS
    while True:
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/v2/", timeout=2):
                return
        except (urllib.error.URLError, OSError):
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.fixture(scope="session")
def local_registry() -> Iterator[str]:
    """Start ``registry:2`` and yield its address, ``127.0.0.1:<port>``."""
    # An explicit host port: on Docker Desktop the daemon pushes to 127.0.0.1:<port> from inside
    # its VM, and only a port the daemon was asked for is bound there (a random one is not).
    port = _free_port()
    container = DockerContainer(REGISTRY_IMAGE).with_bind_ports(REGISTRY_PORT, port)
    with container:
        _wait_until_ready("127.0.0.1", port)
        yield f"127.0.0.1:{port}"
