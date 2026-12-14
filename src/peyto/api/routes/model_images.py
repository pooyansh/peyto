"""Model image catalog routes: record an image the build CLI made, list images, retire one.

Rows are never edited or deleted: an image is retired (hidden from new work) or it stays.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Annotated, Any, Literal

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator, model_validator

from peyto.api._specs_access import decode_cursor, encode_cursor
from peyto.api.deps import ADMIN, VIEWER, Principal, get_conn, require_role
from peyto.api.schemas import Page
from peyto.contracts import Capabilities
from peyto.executor.port import ImageRef
from peyto.runner.contract import ContractError, check_contract

__all__ = ["router"]

router = APIRouter()
DEFAULT_LIMIT = 100
MAX_LIMIT = 500
Conn = psycopg.Connection[Any]
# The same grammar as the CHECK of core.model_images.ref (migration 150).
_DB_REF = re.compile(
    r"^((localhost|[a-z0-9-]+(\.[a-z0-9-]+)+)(:[0-9]+)?|[a-z0-9.-]+:[0-9]+)"
    r"/[a-z0-9._/-]+@sha256:[0-9a-f]{64}$"
)
_COLUMNS = (
    "ref, repository, lock_hash, plugin, plugin_version, capabilities, params_schema,"
    " retrain_strategies, contract, python, peyto_version, conformance, requirements,"
    " created_at, created_by, retired_at"
)


class _Fields(BaseModel):
    """The columns every catalog row has (no validation beyond types)."""

    ref: str
    repository: str
    lock_hash: Annotated[str, Field(min_length=1)]
    plugin: Annotated[str, Field(min_length=1)]
    plugin_version: Annotated[str, Field(min_length=1)]
    capabilities: dict[str, Any]
    params_schema: dict[str, Any]
    retrain_strategies: list[str] = Field(default_factory=lambda: ["full"], min_length=1)
    contract: str
    python: Annotated[str, Field(min_length=1)]
    peyto_version: Annotated[str, Field(min_length=1)]
    conformance: Literal["passed", "failed"]
    requirements: list[str] = Field(default_factory=list)


class ModelImageIn(_Fields):
    """Body of ``POST /v1/model-images``: a catalog row without who and when."""

    @field_validator("ref")
    @classmethod
    def _qualified_digest(cls, value: str) -> str:
        ImageRef.parse(value)  # ValueError becomes a 422
        if _DB_REF.match(value) is None:
            raise ValueError("ref must use a lowercase registry host, as the catalog requires")
        return value

    @field_validator("contract")
    @classmethod
    def _supported_contract(cls, value: str) -> str:
        try:
            check_contract(value)
        except ContractError as exc:
            raise ValueError(str(exc)) from exc
        return value

    @field_validator("capabilities")
    @classmethod
    def _complete_capabilities(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            Capabilities.from_json(value)
        except TypeError as exc:
            raise ValueError(f"incomplete capabilities: {exc}") from exc
        return value

    @model_validator(mode="after")
    def _repository_matches_ref(self) -> ModelImageIn:
        if ImageRef.parse(self.ref).repository != self.repository:
            raise ValueError("repository is not the repository of ref")
        return self


class ModelImageOut(_Fields):
    """A catalog row as stored. Rows are not re-validated: an old one is still listed."""

    created_at: datetime
    created_by: str
    retired_at: datetime | None = None


def _out(row: tuple[Any, ...]) -> ModelImageOut:
    keys = [c.strip() for c in _COLUMNS.split(",")]
    return ModelImageOut.model_validate(dict(zip(keys, row, strict=True)))


def _is_ts(value: str) -> bool:
    try:
        return datetime.fromisoformat(value).tzinfo is not None
    except ValueError:
        return False


@router.post("/model-images", status_code=201, response_model=ModelImageOut)
def record_image(
    body: ModelImageIn,
    principal: Principal = Depends(require_role(ADMIN)),
    conn: Conn = Depends(get_conn),
) -> ModelImageOut:
    """Record a built image in the catalog (409 if its ref is already recorded)."""
    try:
        row = conn.execute(
            "INSERT INTO core.model_images (ref, repository, lock_hash, plugin, plugin_version,"
            " capabilities, params_schema, retrain_strategies, contract, python, peyto_version,"
            " conformance, requirements, created_by)"
            " VALUES (%(ref)s, %(repository)s, %(lock_hash)s, %(plugin)s, %(plugin_version)s,"
            " %(capabilities)s, %(params_schema)s, %(retrain_strategies)s, %(contract)s,"
            " %(python)s, %(peyto_version)s, %(conformance)s, %(requirements)s, %(created_by)s)"
            f" RETURNING {_COLUMNS}",
            {
                **body.model_dump(exclude={"capabilities", "params_schema"}),
                "capabilities": psycopg.types.json.Jsonb(body.capabilities),
                "params_schema": psycopg.types.json.Jsonb(body.params_schema),
                "created_by": principal.name,
            },
        ).fetchone()
    except psycopg.errors.UniqueViolation:
        conn.rollback()
        raise HTTPException(status_code=409, detail="image already recorded") from None
    except psycopg.errors.CheckViolation as exc:
        conn.rollback()
        raise HTTPException(status_code=422, detail="the catalog refused this row") from exc
    conn.commit()
    assert row is not None
    return _out(row)


@router.get("/model-images", response_model=Page[ModelImageOut])
def list_images(
    plugin: Annotated[str | None, Query()] = None,
    include_retired: Annotated[bool, Query()] = False,
    limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = DEFAULT_LIMIT,
    cursor: str | None = None,
    _: Principal = Depends(require_role(VIEWER)),
    conn: Conn = Depends(get_conn),
) -> Page[ModelImageOut]:
    """Active images (retired ones too with ``include_retired``), newest first, paged."""
    after: tuple[str, str] | None = None
    if cursor is not None:
        created, last_ref = decode_cursor(cursor, 2)
        if not (isinstance(created, str) and isinstance(last_ref, str) and _is_ts(created)):
            raise HTTPException(status_code=422, detail="invalid cursor")
        after = (created, last_ref)
    rows = conn.execute(
        f"SELECT {_COLUMNS} FROM core.model_images"
        " WHERE (%(all)s OR retired_at IS NULL)"
        " AND (%(plugin)s::text IS NULL OR plugin = %(plugin)s)"
        " AND (%(created)s::timestamptz IS NULL"
        "      OR created_at < %(created)s::timestamptz"
        "      OR (created_at = %(created)s::timestamptz AND ref > %(ref)s))"
        " ORDER BY created_at DESC, ref LIMIT %(n)s",
        {
            "plugin": plugin,
            "all": include_retired,
            "created": None if after is None else after[0],
            "ref": None if after is None else after[1],
            "n": limit + 1,
        },
    ).fetchall()
    conn.rollback()
    items = [_out(r) for r in rows]
    page, more = items[:limit], len(items) > limit
    next_cursor = encode_cursor(page[-1].created_at.isoformat(), page[-1].ref) if more else None
    return Page[ModelImageOut](items=page, next_cursor=next_cursor)


@router.post("/model-images/{ref:path}/retire", response_model=ModelImageOut)
def retire_image(
    ref: str,
    _: Principal = Depends(require_role(ADMIN)),
    conn: Conn = Depends(get_conn),
) -> ModelImageOut:
    """Hide an image from new work; 404 if it is unknown or already retired."""
    row = conn.execute(
        "UPDATE core.model_images SET retired_at = now()"
        f" WHERE ref = %s AND retired_at IS NULL RETURNING {_COLUMNS}",
        (ref,),
    ).fetchone()
    conn.commit()
    if row is None:
        raise HTTPException(status_code=404, detail="unknown or already retired image")
    return _out(row)
