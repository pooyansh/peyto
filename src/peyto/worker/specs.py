"""Load the spec a job runs against, and build its plugin."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import psycopg
from packaging.specifiers import SpecifierSet

from peyto.contracts import Forecaster, ForecastInputs
from peyto.executor.port import DEFAULT_PROFILE, ResourceProfile
from peyto.jobqueue.client import Job
from peyto.plugins.catalog import PluginCatalog, PluginInfo
from peyto.plugins.discovery import discover_plugins
from peyto.runner import ops
from peyto.runner.ops import build_plugin
from peyto.specs.loading import load_spec, spec_grid
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecVersion
from peyto.timegrid import TimeGrid

__all__ = [
    "SpecCache",
    "build_plugin",
    "fit_model",
    "load_cached_spec",
    "load_job_spec",
    "plugin_class",
    "plugin_info",
    "profile_for",
]


SpecCache = dict[tuple[str, int], tuple[SpecVersion, ForecastSpec]]
MAX_CACHED_SPECS = 64


def load_cached_spec(
    conn: psycopg.Connection[Any], job: Job, cache: SpecCache | None
) -> tuple[SpecVersion, ForecastSpec]:
    """The job's stored spec version and model; a pinned version is read once per ``cache``.

    Only a pinned version is cached (stored versions are immutable); an unpinned job reads the
    latest version every time.

    Raises:
        ValueError: If the job has no spec.
        SpecNotFound: If the spec or version does not exist.
    """
    if job.spec_name is None:
        raise ValueError(f"{job.kind} job {job.id} has no spec_name")
    if cache is None or job.spec_version is None:
        return load_spec(conn, job.spec_name, job.spec_version)
    key = (job.spec_name, job.spec_version)
    hit = cache.get(key)
    if hit is None:
        if len(cache) >= MAX_CACHED_SPECS:
            cache.clear()
        hit = cache[key] = load_spec(conn, job.spec_name, job.spec_version)
    return hit


def load_job_spec(
    conn: psycopg.Connection[Any], job: Job, cache: SpecCache | None = None
) -> tuple[ForecastSpec, TimeGrid, int]:
    """The job's pinned spec version (latest if unpinned), its grid and the version used.

    Raises:
        ValueError: If the job has no spec.
        SpecNotFound: If the spec or version does not exist.
    """
    stored, spec = load_cached_spec(conn, job, cache)
    return spec, spec_grid(conn, spec), stored.version


def plugin_class(
    spec: ForecastSpec, plugins: Mapping[str, type[Forecaster]] | None = None
) -> type[Forecaster]:
    """The installed plugin class the spec asks for.

    Args:
        spec: The spec naming the plugin.
        plugins: Installed plugins by name; defaults to :func:`discover_plugins`.

    Raises:
        LookupError: If the plugin is not installed in this image or its version does not
            satisfy the spec's plugin_version requirement.
    """
    installed = discover_plugins() if plugins is None else plugins
    cls = installed.get(spec.model.plugin)
    if cls is None:
        raise LookupError(f"plugin {spec.model.plugin!r} is not installed in this image")

    # Check version compatibility
    try:
        specifier = SpecifierSet(spec.model.plugin_version)
    except Exception as e:
        raise LookupError(
            f"plugin {cls.name!r} has invalid version specifier {spec.model.plugin_version!r}: {e}"
        ) from e

    if cls.version not in specifier:
        raise LookupError(
            f"plugin {cls.name!r} version {cls.version!r} does not satisfy "
            f"required range {spec.model.plugin_version!r}"
        )

    return cls


def plugin_info(
    spec: ForecastSpec, catalog: PluginCatalog, fit_image: str | None = None
) -> PluginInfo:
    """The plugin the spec's fit runs: the one in ``fit_image``, else the installed one.

    ``fit_image`` is the digest reference pinned in the job payload at creation. A retired
    image is still found: the job was placed before it was retired.

    Raises:
        LookupError: If the image is not in the catalog or provides another plugin, or without
            an image the plugin is not installed here at an accepted version.
    """
    if not fit_image:
        return PluginInfo.from_class(plugin_class(spec, catalog.classes()))
    info = catalog.image(fit_image, include_retired=True)
    if info is None:
        raise LookupError(f"model image {fit_image} is not in the catalog")
    if info.name != spec.model.plugin:
        raise LookupError(
            f"model image {fit_image} provides plugin {info.name!r}, "
            f"the spec asks for {spec.model.plugin!r}"
        )
    return info


def profile_for(spec: ForecastSpec, profiles: Mapping[str, ResourceProfile]) -> ResourceProfile:
    """The resource profile ``model.compute`` names.

    Raises:
        LookupError: If this deployment defines no such profile.
    """
    name = spec.model.compute
    profile = profiles.get(name)
    if profile is None:
        if name == DEFAULT_PROFILE.name:
            return DEFAULT_PROFILE
        raise LookupError(f"compute profile {name!r} is not defined (PEYTO_EXECUTOR_PROFILES)")
    return profile


def fit_model(
    cls: type[Forecaster],
    spec: ForecastSpec,
    inputs: ForecastInputs,
    *,
    params: Mapping[str, Any] | None = None,
) -> Forecaster:
    """Build the plugin and fit it on ``inputs`` (unfitted when it needs no fit).

    ``params`` default to the spec's model params; pass another model's saved params to refit
    it (the seed is always the spec's).
    """
    return ops.fit_model(
        cls, spec.model.params if params is None else params, inputs, seed=spec.model.seed
    )
