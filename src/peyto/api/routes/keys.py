"""API-key management (admin only). Plaintext keys are returned once, at creation."""

from __future__ import annotations

from typing import Annotated, Any, Literal

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field

from peyto.api.deps import ADMIN, Principal, get_conn, require_role

__all__ = ["router"]

Role = Literal["viewer", "modeler", "approver", "admin", "service"]
SHA256_HEX_LEN = 64

router = APIRouter()


class KeyCreate(BaseModel):
    """Request body of ``POST /v1/keys``."""

    principal: Annotated[str, Field(min_length=1)]
    roles: Annotated[list[Role], Field(min_length=1)]


class KeyCreated(BaseModel):
    """The new key; ``key`` is shown only here."""

    key: str
    principal: str
    roles: list[str]


@router.post("/keys", status_code=201, response_model=KeyCreated)
def create_key(
    body: KeyCreate,
    _: Principal = Depends(require_role(ADMIN)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> KeyCreated:
    """Create a key for a principal."""
    row = conn.execute(
        "SELECT core.create_api_key(%s, %s)", (body.principal, list(body.roles))
    ).fetchone()
    conn.commit()
    assert row is not None
    return KeyCreated(key=row[0], principal=body.principal, roles=list(body.roles))


@router.delete("/keys/{key_sha256_hex}", status_code=204)
def revoke_key(
    key_sha256_hex: str,
    _: Principal = Depends(require_role(ADMIN)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> Response:
    """Revoke a key by the hex sha256 of its plaintext; 404 if unknown or already revoked."""
    try:
        digest = bytes.fromhex(key_sha256_hex)
    except ValueError:
        digest = b""
    if len(key_sha256_hex) != SHA256_HEX_LEN or not digest:
        raise HTTPException(status_code=422, detail="key id must be 64 hex characters")
    row = conn.execute("SELECT core.revoke_api_key(%s)", (digest,)).fetchone()
    conn.commit()
    if row is None or not row[0]:
        raise HTTPException(status_code=404, detail="unknown or already revoked key")
    return Response(status_code=204)
