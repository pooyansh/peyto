"""Compare the dependencies recorded with a model version against the installed ones.

Only the plugin's own dependency tree is compared (its distribution and the transitive
requirements), not the whole environment: a notebook registration records tools such as
marimo that a worker image never has.
"""

from __future__ import annotations

import importlib.metadata
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast, get_args

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

from peyto.registry.port import RegistryError

__all__ = [
    "DependencyMismatch",
    "DepsPolicy",
    "Drift",
    "check_dependencies",
    "dependency_drift",
    "deps_policy_from_env",
    "plugin_distributions",
]

DepsPolicy = Literal["warn", "refuse", "off"]
ENV_VAR = "PEYTO_DEPS_CHECK"

_log = logging.getLogger(__name__)
_WARNED: set[tuple[str, int]] = set()


class _RequirementsSource(Protocol):
    def requirements(self, name: str, version: int) -> tuple[str, ...]: ...


@dataclass(frozen=True)
class Drift:
    """One dependency whose installed version differs from the recorded one.

    Attributes:
        name: Canonical distribution name.
        recorded: Version recorded at registration.
        installed: Installed version, or ``None`` when the distribution is gone.
    """

    name: str
    recorded: str
    installed: str | None

    def __str__(self) -> str:
        return f"{self.name} {self.recorded}→{self.installed or 'not installed'}"


class DependencyMismatch(RegistryError):
    """The installed dependencies of a plugin differ from those the version was built with."""

    def __init__(self, model: str, version: int, drift: tuple[Drift, ...]) -> None:
        self.drift = drift
        super().__init__(
            f"model {model} v{version}: dependencies differ from registration: "
            + ", ".join(str(d) for d in drift)
        )


def deps_policy_from_env(environ: Mapping[str, str]) -> DepsPolicy:
    """The ``PEYTO_DEPS_CHECK`` policy (default ``warn``).

    Raises:
        ValueError: If the variable holds anything but ``warn``, ``refuse`` or ``off``.
    """
    value = environ.get(ENV_VAR, "warn")
    if value not in get_args(DepsPolicy):
        raise ValueError(f"{ENV_VAR} must be one of {list(get_args(DepsPolicy))}, got {value!r}")
    return cast(DepsPolicy, value)


def _installed_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _required_names(dist_name: str) -> list[str]:
    """Names of the unconditional requirements of an installed distribution."""
    try:
        requires = importlib.metadata.requires(dist_name) or []
    except importlib.metadata.PackageNotFoundError:
        return []
    names: list[str] = []
    for line in requires:
        try:
            req = Requirement(line)
        except InvalidRequirement:
            continue
        # extra="" is False for extras-only requirements and evaluates environment markers.
        if req.marker is None or req.marker.evaluate({"extra": ""}):
            names.append(req.name)
    return names


def plugin_distributions(plugin_cls: type[Any]) -> frozenset[str]:
    """Canonical names of the plugin's distribution and its installed transitive requirements.

    Empty when the plugin's module belongs to no distribution (defined in a test or notebook).
    """
    top = plugin_cls.__module__.split(".")[0]
    pending = list(importlib.metadata.packages_distributions().get(top, []))
    seen: set[str] = set()
    while pending:
        name = canonicalize_name(pending.pop())
        if name in seen or _installed_version(name) is None:
            continue
        seen.add(name)
        pending.extend(_required_names(name))
    return frozenset(seen)


def dependency_drift(recorded: tuple[str, ...], dists: frozenset[str]) -> tuple[Drift, ...]:
    """Distributions in ``dists`` whose installed version differs from the recorded one."""
    wanted = {canonicalize_name(d) for d in dists}
    drift: list[Drift] = []
    for line in recorded:
        name, sep, version = line.partition("==")
        canonical = canonicalize_name(name.strip())
        if not sep or canonical not in wanted:
            continue
        installed = _installed_version(canonical)
        if installed != version.strip():
            drift.append(Drift(canonical, version.strip(), installed))
    return tuple(sorted(drift, key=lambda d: d.name))


def check_dependencies(
    registry: _RequirementsSource,
    name: str,
    version: int,
    plugin_cls: type[Any],
    policy: DepsPolicy,
    *,
    log: logging.Logger = _log,
) -> tuple[Drift, ...]:
    """Compare the version's recorded dependencies with the installed ones.

    Args:
        registry: Registry holding the version's recorded requirements.
        name: Model name.
        version: Model version number.
        plugin_cls: The plugin class that will run the model.
        policy: ``off`` skips, ``warn`` logs once per version and process, ``refuse`` raises.
        log: Logger for the warning.

    Returns:
        The drifted dependencies (empty when there are none or the check does not apply).

    Raises:
        DependencyMismatch: If ``policy`` is ``refuse`` and a dependency drifted.
    """
    if policy == "off":
        return ()
    recorded = registry.requirements(name, version)
    if not recorded:
        return ()
    drift = dependency_drift(recorded, plugin_distributions(plugin_cls))
    if not drift:
        return ()
    if policy == "refuse":
        raise DependencyMismatch(name, version, drift)
    if (name, version) not in _WARNED:
        _WARNED.add((name, version))
        log.warning("%s", DependencyMismatch(name, version, drift))
    return drift
