"""Model routes: versions, runnable check, gate dry run, promotion, rollback and history.

Evidence for the gate is assembled by :mod:`peyto.promotion.evidence`; its docstring lists which
sources are placeholders until M6 workers record backtest evidence.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from peyto.api.deps import (
    APPROVER,
    VIEWER,
    PlacementContext,
    Principal,
    get_conn,
    get_placement_context,
    get_registry,
    require_role,
)
from peyto.lineage.promotion import promotion_hook
from peyto.promotion import service
from peyto.promotion.evidence import GateSetupError, assemble_evidence, version_problems
from peyto.promotion.gate import Evidence, GateConfig, GateResult, evaluate
from peyto.promotion.service import GateFailed, PromotionError, PromotionRecord
from peyto.registry import (
    ModelRegistry,
    ModelVersion,
    RegistryError,
    VersionNotFound,
)

__all__ = ["router"]

ALIAS_PREVIOUS = "previous_champion"
DEFAULT_HORIZON = 1
DEFAULT_PAGE = 50
MAX_PAGE = 200

router = APIRouter()
Conn = psycopg.Connection[Any]


class VersionOut(BaseModel):
    """A registered model version."""

    number: int
    run_id: str
    aliases: list[str]
    tags: dict[str, str]
    created_at: datetime


class PromoteBody(BaseModel):
    """Body of ``PUT /v1/models/{name}/aliases/champion``."""

    version: int
    reason: str = ""


class RollbackBody(BaseModel):
    """Body of ``POST /v1/models/{name}:rollback``."""

    reason: str = ""
    to_version: int | None = None


class ChampionChange(BaseModel):
    """Result of a promotion or rollback."""

    champion: int
    previous: int | None


class PromotionOut(BaseModel):
    """One audit row."""

    id: str
    from_version: int | None
    to_version: int
    kind: str
    actor: str
    reason: str
    gate: dict[str, Any] | None
    state: str
    created_at: datetime
    finished_at: datetime | None


class PromotionPage(BaseModel):
    """A page of audit rows, newest first."""

    items: list[PromotionOut]
    total: int
    limit: int
    offset: int


def _out(v: ModelVersion) -> VersionOut:
    return VersionOut(
        number=v.number,
        run_id=v.run_id,
        aliases=list(v.aliases),
        tags=dict(v.tags),
        created_at=v.created_at,
    )


def _not_found(exc: RegistryError) -> HTTPException:
    return HTTPException(status_code=404, detail=str(exc))


def _evidence(
    conn: Conn,
    registry: ModelRegistry,
    name: str,
    version: int,
    placement: PlacementContext,
) -> tuple[GateConfig, Evidence]:
    """Gate config and evidence for a candidate; the seam M6 replaces (see module docstring)."""
    try:
        return assemble_evidence(
            conn,
            registry,
            name,
            version,
            catalog=placement.catalog,
            container_backend=placement.container_backend,
        )
    except VersionNotFound as exc:
        raise _not_found(exc) from exc
    except GateSetupError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def _gate(
    conn: Conn,
    registry: ModelRegistry,
    name: str,
    version: int,
    approver: str | None,
    placement: PlacementContext,
) -> GateResult:
    config, evidence = _evidence(conn, registry, name, version, placement)
    return evaluate(config, evidence, approver=approver)


def _change(registry: ModelRegistry, name: str, record: PromotionRecord) -> ChampionChange:
    return ChampionChange(
        champion=record.to_version, previous=registry.resolve(name, ALIAS_PREVIOUS)
    )


@router.get("/models/{name}/versions", response_model=list[VersionOut])
def list_versions(
    name: str,
    _: Principal = Depends(require_role(VIEWER)),
    registry: ModelRegistry = Depends(get_registry),
) -> list[VersionOut]:
    """All versions of a model, ascending."""
    try:
        return [_out(v) for v in registry.list_versions(name)]
    except VersionNotFound as exc:
        raise _not_found(exc) from exc


@router.get("/models/{name}/versions/{version}", response_model=VersionOut)
def get_version(
    name: str,
    version: int,
    _: Principal = Depends(require_role(VIEWER)),
    registry: ModelRegistry = Depends(get_registry),
) -> VersionOut:
    """One version."""
    try:
        return _out(registry.get_version(name, version))
    except VersionNotFound as exc:
        raise _not_found(exc) from exc


@router.get("/models/{name}/versions/{version}/runnable")
def get_runnable(
    name: str,
    version: int,
    horizon: Annotated[int, Query(ge=1)] = DEFAULT_HORIZON,
    _: Principal = Depends(require_role(VIEWER)),
    registry: ModelRegistry = Depends(get_registry),
    placement: PlacementContext = Depends(get_placement_context),
) -> dict[str, Any]:
    """Why a version cannot serve a request; ``problems`` is empty when it can."""
    try:
        problems = version_problems(
            registry.get_version(name, version),
            horizon,
            catalog=placement.catalog,
            container_backend=placement.container_backend,
        )
    except VersionNotFound as exc:
        raise _not_found(exc) from exc
    return {"runnable": not problems, "problems": problems}


@router.get("/models/{name}/versions/{version}/gate")
def get_gate(
    name: str,
    version: int,
    _: Principal = Depends(require_role(VIEWER)),
    conn: Conn = Depends(get_conn),
    registry: ModelRegistry = Depends(get_registry),
    placement: PlacementContext = Depends(get_placement_context),
) -> dict[str, Any]:
    """Dry-run the promotion gate (no approver, so approval stays pending)."""
    return _gate(conn, registry, name, version, None, placement).to_dict()


@router.put("/models/{name}/aliases/champion", response_model=ChampionChange)
def promote(
    name: str,
    body: PromoteBody,
    request: Request,
    principal: Principal = Depends(require_role(APPROVER)),
    conn: Conn = Depends(get_conn),
    registry: ModelRegistry = Depends(get_registry),
    placement: PlacementContext = Depends(get_placement_context),
) -> ChampionChange | JSONResponse:
    """Evaluate the gate for the caller as approver and promote on success."""
    result = _gate(conn, registry, name, body.version, principal.name, placement)
    try:
        record = service.promote(
            conn,
            registry,
            name,
            body.version,
            actor=principal.name,
            reason=body.reason,
            gate=result,
            on_promoted=promotion_hook(request.app.state.lineage),
        )
    except GateFailed as exc:
        return JSONResponse(
            status_code=409, content={"detail": str(exc), "reasons": list(exc.reasons)}
        )
    except VersionNotFound as exc:
        raise _not_found(exc) from exc
    return _change(registry, name, record)


@router.post("/models/{name}:rollback", response_model=ChampionChange)
def rollback(
    name: str,
    body: RollbackBody,
    request: Request,
    principal: Principal = Depends(require_role(APPROVER)),
    conn: Conn = Depends(get_conn),
    registry: ModelRegistry = Depends(get_registry),
) -> ChampionChange:
    """Roll the champion back one promotion, or to ``to_version``."""
    try:
        record = service.rollback(
            conn,
            registry,
            name,
            actor=principal.name,
            reason=body.reason,
            to_version=body.to_version,
            on_promoted=promotion_hook(request.app.state.lineage),
        )
    except VersionNotFound as exc:
        raise _not_found(exc) from exc
    except PromotionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _change(registry, name, record)


@router.get("/models/{name}/promotions", response_model=PromotionPage)
def list_promotions(
    name: str,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = DEFAULT_PAGE,
    offset: Annotated[int, Query(ge=0)] = 0,
    _: Principal = Depends(require_role(VIEWER)),
    conn: Conn = Depends(get_conn),
    registry: ModelRegistry = Depends(get_registry),
) -> PromotionPage:
    """Promotion and rollback audit rows, newest first."""
    try:
        registry.list_versions(name)
    except VersionNotFound as exc:
        raise _not_found(exc) from exc
    rows = service.history(conn, name)
    items = [
        PromotionOut(
            id=str(r.id),
            from_version=r.from_version,
            to_version=r.to_version,
            kind=r.kind,
            actor=r.actor,
            reason=r.reason,
            gate=r.gate,
            state=r.state,
            created_at=r.created_at,
            finished_at=r.finished_at,
        )
        for r in rows[offset : offset + limit]
    ]
    return PromotionPage(items=items, total=len(rows), limit=limit, offset=offset)
