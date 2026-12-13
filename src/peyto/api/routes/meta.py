"""Meta routes: installed plugins and grids, liveness and readiness."""

from __future__ import annotations

import logging
from importlib.metadata import entry_points
from typing import Any

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from peyto.api.deps import VIEWER, Principal, connect, get_catalog, get_settings, require_role
from peyto.api.settings import ApiSettings
from peyto.plugins import catalog as plugin_catalog
from peyto.registry import ALIAS_CHAMPION

__all__ = ["public_router", "router"]

_LOG = logging.getLogger(__name__)
GRID_GROUP = "peyto.grids"
READYZ_PROBE_MODEL = "readyz-probe"

router = APIRouter()
public_router = APIRouter()


class PluginInfo(BaseModel):
    """A model plugin: installed in the platform image, or provided by a model image.

    ``image`` is the digest reference of the model image for an image-provided plugin and null
    for an installed one; ``conformance`` is the build-time result of an image.
    """

    name: str
    version: str
    capabilities: dict[str, Any]
    params_schema: dict[str, Any]
    image: str | None = None
    conformance: str | None = None


class GridInfo(BaseModel):
    """An installed grid kind."""

    kind: str


def _info(plugin: plugin_catalog.PluginInfo) -> PluginInfo:
    return PluginInfo(
        name=plugin.name,
        version=plugin.version,
        capabilities=plugin.capabilities.to_json(),
        params_schema=dict(plugin.params_schema),
        image=None if plugin.image is None else str(plugin.image),
        conformance=plugin.conformance,
    )


@router.get("/plugins", response_model=list[PluginInfo])
def list_plugins(
    _: Principal = Depends(require_role(VIEWER)),
    catalog: plugin_catalog.PluginCatalog = Depends(get_catalog),
) -> list[PluginInfo]:
    """Installed model plugins, then the plugins provided by active model images."""
    installed = catalog.installed()
    images = sorted(catalog.images(), key=lambda p: (p.name, p.version))
    return [_info(installed[name]) for name in sorted(installed)] + [_info(i) for i in images]


@router.get("/plugins/{name}", response_model=PluginInfo)
def get_plugin(
    name: str,
    _: Principal = Depends(require_role(VIEWER)),
    catalog: plugin_catalog.PluginCatalog = Depends(get_catalog),
) -> PluginInfo:
    """One plugin (the installed one, else the newest model image's); 404 if unknown."""
    plugin = catalog.installed_info(name) or catalog.newest_image(name)
    if plugin is None:
        raise HTTPException(status_code=404, detail=f"unknown plugin {name!r}")
    return _info(plugin)


@router.get("/grids", response_model=list[GridInfo])
def list_grids(_: Principal = Depends(require_role(VIEWER))) -> list[GridInfo]:
    """Installed grid kinds."""
    return [GridInfo(kind=n) for n in sorted({ep.name for ep in entry_points(group=GRID_GROUP)})]


@public_router.get("/healthz")
def healthz() -> dict[str, str]:
    """Liveness; touches nothing external."""
    return {"status": "ok"}


def _check_db(settings: ApiSettings) -> str | None:
    try:
        with connect(settings.dsn) as conn:
            conn.execute("SELECT 1")
    except psycopg.Error as exc:
        _LOG.warning("readyz: postgres unreachable: %s", exc)
        return "postgres unreachable"
    return None


def _check_registry(request: Request) -> str | None:
    registry = request.app.state.registry
    if registry is None:
        _LOG.warning("readyz: registry not configured")
        return "registry not configured"
    try:
        registry.resolve(READYZ_PROBE_MODEL, ALIAS_CHAMPION)
    except Exception as exc:  # any adapter failure means not ready
        _LOG.warning("readyz: registry unreachable: %s: %s", type(exc).__name__, exc)
        return "registry unreachable"
    return None


@public_router.get("/readyz")
def readyz(request: Request, settings: ApiSettings = Depends(get_settings)) -> JSONResponse:
    """Readiness: Postgres reachable as api_role and the registry reachable.

    Public, so the answer names only the failing dependency; the cause goes to the log.
    """
    reasons = [r for r in (_check_db(settings), _check_registry(request)) if r is not None]
    if reasons:
        return JSONResponse(status_code=503, content={"detail": "not ready", "reasons": reasons})
    return JSONResponse(content={"status": "ready"})
