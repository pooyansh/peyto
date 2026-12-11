"""Compare the dependencies recorded with a model version against the installed ones.

Only the requirements of the plugin's distribution (transitively, with the extras each
requirement asks for) are compared, not the whole environment: a notebook registration records
tools such as marimo that a worker image never has. The plugin's own distribution is never
compared; ``plugin_version`` and the loader already cover it.
"""

from __future__ import annotations

import importlib.metadata
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast, get_args

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name

from peyto.registry.loader import LoadedModel
from peyto.registry.port import ModelRegistry, RegistryError

__all__ = [
    "DependencyCheckFailed",
    "DependencyMismatch",
    "DepsPolicy",
    "Drift",
    "check_dependencies",
    "dependency_drift",
    "deps_policy_from_env",
    "load_checked",
    "plugin_distributions",
]

DepsPolicy = Literal["warn", "refuse", "off"]
ENV_VAR = "PEYTO_DEPS_CHECK"
PLATFORM_DIST = "peyto"
PINNED_OPERATORS = frozenset({"==", "==="})

_log = logging.getLogger(__name__)
_WARNED: set[tuple[Any, ...]] = set()
_DRIFT: dict[tuple[str, int], tuple[Drift, ...]] = {}
_DISTS: dict[type, frozenset[str]] = {}


def _reset_for_tests() -> None:
    """Forget every cached result and logged warning (tests only)."""
    _WARNED.clear()
    _DRIFT.clear()
    _DISTS.clear()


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


class DependencyCheckFailed(RegistryError):
    """The check itself could not run (recorded requirements or metadata unreadable)."""

    def __init__(self, model: str, version: int, cause: Exception) -> None:
        super().__init__(
            f"model {model} v{version}: dependency check failed: {type(cause).__name__}"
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


def _requirements_of(dist_name: str, extras: frozenset[str]) -> list[Requirement]:
    """Requirements of an installed distribution that apply with ``extras`` requested."""
    try:
        lines = importlib.metadata.requires(dist_name) or []
    except importlib.metadata.PackageNotFoundError:
        return []
    active = ("", *sorted(extras))
    found: list[Requirement] = []
    for line in lines:
        try:
            req = Requirement(line)
        except InvalidRequirement:
            continue
        if req.marker is None or any(req.marker.evaluate({"extra": e}) for e in active):
            found.append(req)
    return found


def _asked(req: Requirement) -> tuple[str, frozenset[str]]:
    return req.name, frozenset(canonicalize_name(e) for e in req.extras)


def _walk(roots: list[Requirement]) -> frozenset[str]:
    """Canonical names of ``roots`` and what they require, installed ones only."""
    found: set[str] = set()
    seen: set[tuple[str, frozenset[str]]] = set()
    pending = [_asked(r) for r in roots]
    while pending:
        raw, extras = pending.pop()
        name = canonicalize_name(raw)
        if (name, extras) in seen or _installed_version(name) is None:
            continue
        seen.add((name, extras))
        found.add(name)
        for req in _requirements_of(name, extras):
            pending.append(_asked(req))
    return frozenset(found)


def plugin_distributions(plugin_cls: type[Any]) -> frozenset[str]:
    """Canonical names the plugin's dependencies are compared on (cached per class).

    The requirements of the distribution that provides the plugin's module, transitively and
    with the extras each requirement asks for; the plugin's own distribution and ``peyto`` are
    left out. Empty when the module belongs to no distribution (a test, a notebook, or an
    editable install without metadata).
    """
    cached = _DISTS.get(plugin_cls)
    if cached is not None:
        return cached
    top = plugin_cls.__module__.split(".")[0]
    owners = importlib.metadata.packages_distributions().get(top, [])
    if not owners:
        _log.debug("module %s belongs to no distribution; dependency check skipped", top)
    own = {canonicalize_name(o) for o in owners} | {PLATFORM_DIST}
    seeds: list[Requirement] = []
    for owner in owners:
        seeds.extend(_requirements_of(canonicalize_name(owner), frozenset()))
    result = _walk(seeds) - own if owners else frozenset()
    _DISTS[plugin_cls] = result
    return result


def _parse_pin(line: str) -> tuple[str, str] | None:
    """``(canonical name, version)`` of a ``==``/``===`` requirement line, else ``None``."""
    try:
        req = Requirement(line.strip())
        specs = list(SpecifierSet(str(req.specifier)))
    except (InvalidRequirement, ValueError):
        return None
    if len(specs) != 1 or specs[0].operator not in PINNED_OPERATORS or "*" in specs[0].version:
        return None
    return canonicalize_name(req.name), specs[0].version


def dependency_drift(recorded: tuple[str, ...], dists: frozenset[str]) -> tuple[Drift, ...]:
    """Distributions in ``dists`` whose installed version differs from the recorded one."""
    wanted = {canonicalize_name(d) for d in dists}
    drift: list[Drift] = []
    for line in recorded:
        pin = _parse_pin(line)
        if pin is None or pin[0] not in wanted:
            continue
        name, version = pin
        installed = _installed_version(name)
        if installed != version:
            drift.append(Drift(name, version, installed))
    return tuple(sorted(drift, key=lambda d: d.name))


def _warn_once(name: str, version: int, drift: tuple[Drift, ...], log: logging.Logger) -> None:
    key = (name, version, drift)
    if key not in _WARNED:
        _WARNED.add(key)
        log.warning("%s", DependencyMismatch(name, version, drift))


def _drift_of(
    registry: _RequirementsSource, name: str, version: int, plugin_cls: type[Any]
) -> tuple[Drift, ...]:
    recorded = registry.requirements(name, version)
    if not recorded:
        return ()
    return dependency_drift(recorded, plugin_distributions(plugin_cls))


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

    The result is cached per ``(name, version)`` for the life of the process: the recorded
    requirements of a version never change and the installed environment does not change
    while the process runs.

    Args:
        registry: Registry holding the version's recorded requirements.
        name: Model name.
        version: Model version number.
        plugin_cls: The plugin class that will run the model.
        policy: ``off`` skips, ``warn`` logs once per drift and never fails, ``refuse`` raises.
        log: Logger for warnings.

    Returns:
        The drifted dependencies (empty when there are none or the check does not apply).

    Raises:
        DependencyMismatch: If ``policy`` is ``refuse`` and a dependency drifted.
        DependencyCheckFailed: If ``policy`` is ``refuse`` and the check could not run.
    """
    if policy == "off":
        return ()
    key = (name, version)
    drift = _DRIFT.get(key)
    if drift is None:
        try:
            drift = _drift_of(registry, name, version, plugin_cls)
        except Exception as exc:
            if policy == "refuse":
                raise DependencyCheckFailed(name, version, exc) from exc
            if (name, version, "failed") not in _WARNED:
                _WARNED.add((name, version, "failed"))
                log.warning(
                    "model %s v%s: dependency check skipped: %s: %s",
                    name,
                    version,
                    type(exc).__name__,
                    exc,
                )
            _DRIFT[key] = ()
            return ()
        _DRIFT[key] = drift
    if drift and policy == "refuse":
        raise DependencyMismatch(name, version, drift)
    if drift:
        _warn_once(name, version, drift, log)
    return drift


def load_checked(
    registry: ModelRegistry,
    name: str,
    version: int,
    policy: DepsPolicy,
    *,
    plugins: Mapping[str, type[Any]] | None = None,
) -> LoadedModel:
    """Load a version after checking its dependencies.

    The plugin name comes from the version's ``plugin`` tag, so a refused version is rejected
    before its artifact is read. Versions without that tag are checked right after the load.

    Raises:
        DependencyMismatch: Under ``refuse``, if a dependency drifted.
        DependencyCheckFailed: Under ``refuse``, if the check could not run.
        VersionNotFound: If the name or version is unknown.
        PluginNotInstalled: If the plugin is missing or its version differs.
    """
    if plugins is None:
        # Let the registry's loader discover plugins (one discovery point), then check the
        # class it actually loaded. The per-version cache still makes a refusal fail fast.
        loaded = registry.load(name, version)
        if policy != "off":
            check_dependencies(registry, name, version, type(loaded.forecaster), policy)
        return loaded
    tagged = registry.get_version(name, version).tags.get("plugin") if policy != "off" else None
    if tagged is not None and tagged in plugins:
        check_dependencies(registry, name, version, plugins[tagged], policy)
    loaded = registry.load(name, version, plugins=plugins)
    if tagged is None or tagged not in plugins:
        cls = plugins.get(loaded.artifact.plugin)
        if cls is not None:
            check_dependencies(registry, name, version, cls, policy)
    return loaded
