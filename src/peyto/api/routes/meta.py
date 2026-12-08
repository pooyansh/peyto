"""Meta routes: installed plugins and grids, liveness and readiness."""

from __future__ import annotations

import dataclasses
from importlib.metadata import entry_points
from typing import Any

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from peyto.api.deps import VIEWER, Principal, connect, get_settings, require_role
from peyto.api.settings import ApiSettings
from peyto.plugins.discovery import discover_plugins
from peyto.registry import ALIAS_CHAMPION

__all__ = ["public_router", "router"]

GRID_GROUP = "peyto.grids"
READYZ_PROBE_MODEL = "readyz-probe"

router = APIRouter()
public_router = APIRouter()


class PluginInfo(BaseModel):
    """An installed model plugin."""

    name: str
    version: str
    capabilities: dict[str, Any]
    params_schema: dict[str, Any]


class GridInfo(BaseModel):
    """An installed grid kind."""

    kind: str


def _info(name: str) -> PluginInfo:
    plugin = discover_plugins()[name]
    return PluginInfo(
        name=name,
        version=plugin.version,
        capabilities=dataclasses.asdict(plugin.capabilities),
        params_schema=plugin.params_schema.model_json_schema(),
    )


@router.get("/plugins", response_model=list[PluginInfo])
def list_plugins(_: Principal = Depends(require_role(VIEWER))) -> list[PluginInfo]:
    """Installed model plugins."""
    return [_info(name) for name in sorted(discover_plugins())]


@router.get("/plugins/{name}", response_model=PluginInfo)
def get_plugin(name: str, _: Principal = Depends(require_role(VIEWER))) -> PluginInfo:
    """One installed plugin; 404 if unknown."""
    if name not in discover_plugins():
        raise HTTPException(status_code=404, detail=f"unknown plugin {name!r}")
    return _info(name)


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
        return "postgres unreachable: " + (str(exc).strip().splitlines() or ["failed"])[0]
    return None


def _check_registry(request: Request) -> str | None:
    registry = request.app.state.registry
    if registry is None:
        return "registry not configured"
    try:
        registry.resolve(READYZ_PROBE_MODEL, ALIAS_CHAMPION)
    except Exception as exc:  # any adapter failure means not ready
        return f"registry unreachable: {type(exc).__name__}: {exc}"
    return None


@public_router.get("/readyz")
def readyz(request: Request, settings: ApiSettings = Depends(get_settings)) -> JSONResponse:
    """Readiness: Postgres reachable as api_role and the registry reachable."""
    reasons = [r for r in (_check_db(settings), _check_registry(request)) if r is not None]
    if reasons:
        return JSONResponse(status_code=503, content={"detail": "not ready", "reasons": reasons})
    return JSONResponse(content={"status": "ready"})
