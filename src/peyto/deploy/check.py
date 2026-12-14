"""Checks of a deployment: static (config, rendered files, secrets present) and live (HTTP)."""

from __future__ import annotations

import contextlib
import json
import socket
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import yaml

from peyto.deploy.config import DeployConfig

if TYPE_CHECKING:  # httpx is imported where a probe runs, so render and static check skip it
    import httpx

__all__ = [
    "Probe",
    "ProbeResult",
    "compose_secret_names",
    "dex_port_problem",
    "missing_file_secrets",
    "model_notes",
    "probes_for",
    "resolve_to_loopback",
    "run_probes",
    "stale_files",
]

LOGIN_MARKER = {"compose-cloud": "/dex/auth", "aws": "amazoncognito.com/"}


@dataclass(frozen=True)
class Probe:
    """One HTTP request a healthy deployment answers in a known way."""

    name: str
    url: str
    status: int
    location_contains: str | None = None


@dataclass(frozen=True)
class ProbeResult:
    """The outcome of a probe; ``detail`` never carries a response body."""

    probe: Probe
    ok: bool
    detail: str


def model_notes(config: DeployConfig) -> list[str]:
    """Cost and exposure notes for ``models.executor: ecs`` (none for the other executors)."""
    if config.models.executor != "ecs":
        return []
    if config.models.network == "nat":
        return [
            "warning: models.network nat: model containers can reach the internet "
            "through the NAT gateway (use endpoints to keep them off it)"
        ]
    return [
        "note: models.network endpoints adds interface endpoints for ECR (api, dkr) and "
        "CloudWatch Logs in every AZ, about $45 a month for 2 AZs"
    ]


def stale_files(rendered: dict[str, str], out_dir: Path) -> list[str]:
    """Rendered files that are missing from ``out_dir`` or differ from a fresh render."""
    stale = []
    for name, text in sorted(rendered.items()):
        path = out_dir / name
        if not path.is_file() or path.read_text() != text:
            stale.append(name)
    return stale


class _ComposeLoader(yaml.SafeLoader):
    """Safe loader that reads Compose's ``!reset`` / ``!override`` tags as plain nodes."""


def _untagged(loader: yaml.SafeLoader, suffix: str, node: yaml.Node) -> Any:
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node)
    return loader.construct_scalar(node)  # type: ignore[arg-type]


yaml.add_multi_constructor("!", _untagged, Loader=_ComposeLoader)


def compose_secret_names(root: Path) -> list[str]:
    """Top-level secret names of ``compose.cloud.yaml``, sorted."""
    doc = yaml.load((root / "compose.cloud.yaml").read_text(), Loader=_ComposeLoader)
    return sorted(doc.get("secrets", {}))


def missing_file_secrets(names: Sequence[str], folder: Path) -> list[str]:
    """Names with no file in ``folder`` (an empty file counts as present)."""
    return [name for name in names if not (folder / name).is_file()]


def dex_port_problem(folder: Path, https_port: int) -> str | None:
    """Compare the port in the ``dex_config`` issuer with ``https_port``.

    The Dex issuer and redirect URL embed Caddy's HTTPS port, so a changed port needs new secrets.
    A missing file is not a problem here (it is reported as a missing secret). The message names
    ports only, never the file's content.
    """
    path = folder / "dex_config"
    if not path.is_file():
        return None
    try:
        issuer = str(json.loads(path.read_text())["issuer"])
        found = urlsplit(issuer).port
    except (OSError, ValueError, KeyError, TypeError):
        return "dex_config is not readable (expected JSON with an issuer URL)"
    if found == https_port:
        return None
    return (
        f"dex_config issuer uses port {found}, but front_door.https_port is {https_port}; "
        f"regenerate with `peyto-secrets init --store file --https-port {https_port}` "
        "(the Dex issuer carries the port)"
    )


def probes_for(config: DeployConfig) -> list[Probe]:
    """What a healthy deployment answers, per target.

    Raises:
        ValueError: The target has no live probes yet.
    """
    if config.target == "compose":
        probes = [
            Probe("api", "http://127.0.0.1:8000/healthz", 200),
            Probe("console", "http://127.0.0.1:8002/healthz", 200),
            Probe("mlflow", "http://127.0.0.1:5000/health", 200),
        ]
        if config.services.serve.enabled:
            probes.append(Probe("serve", "http://127.0.0.1:8001/healthz", 200))
        return probes
    if config.target == "compose-cloud":
        base = f"https://{config.front_door.host}:{config.front_door.https_port}"
        marker = LOGIN_MARKER["compose-cloud"]
        return [
            Probe("api", f"{base}/healthz", 200),
            Probe("console sign-in", f"{base}/", 302, marker),
            Probe("mlflow sign-in", f"{base}/mlflow/", 302, marker),
        ]
    if config.target == "aws":
        base = f"https://{config.front_door.host}"
        marker = LOGIN_MARKER["aws"]
        return [
            Probe("api", f"{base}/healthz", 200),
            Probe("console sign-in", f"{base}/", 302, marker),
            Probe("mlflow sign-in", f"{base}/mlflow/", 302, marker),
        ]
    raise ValueError(f"no live probes for target {config.target!r} yet")


def run_probes(probes: Sequence[Probe], client: httpx.Client) -> list[ProbeResult]:
    """GET each probe's URL without following redirects; never raises for network errors."""
    import httpx  # the deploy extra; only live checks need it

    results = []
    for probe in probes:
        try:
            response = client.get(probe.url, follow_redirects=False)
        except httpx.HTTPError as exc:
            results.append(ProbeResult(probe, False, type(exc).__name__))
            continue
        location = response.headers.get("location", "")
        ok = response.status_code == probe.status and (
            probe.location_contains is None or probe.location_contains in location
        )
        seen = f"{response.status_code}" + (f" -> {location}" if location else "")
        results.append(
            ProbeResult(probe, ok, seen if ok else f"expected {probe.status}, got {seen}")
        )
    return results


@contextlib.contextmanager
def resolve_to_loopback(host: str, address: str = "127.0.0.1") -> Iterator[None]:
    """Make ``host`` resolve to ``address`` in this process (default: loopback, where Caddy
    publishes unless the deployment binds elsewhere)."""
    real = socket.getaddrinfo

    def patched(name: Any, *args: Any, **kwargs: Any) -> Any:
        return real(address if name == host else name, *args, **kwargs)

    socket.getaddrinfo = patched  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.getaddrinfo = real
