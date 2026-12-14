"""API-key management (admin only). Plaintext keys are returned once, at creation."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Annotated, Any, Literal

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field, field_validator

from peyto.api.deps import ADMIN, Principal, get_conn, hash_key, require_role
from peyto.timegrid import parse_duration

__all__ = ["router"]

Role = Literal["viewer", "modeler", "approver", "admin", "service"]
_KEY_ID = re.compile(r"[0-9a-fA-F]{64}")

router = APIRouter()


class KeyCreate(BaseModel):
    """Request body of ``POST /v1/keys``."""

    principal: Annotated[str, Field(min_length=1)]
    roles: Annotated[list[Role], Field(min_length=1)]
    expires_in: str | None = Field(default=None, description="lifetime such as 24h or 30d")

    @field_validator("expires_in")
    @classmethod
    def _positive_duration(cls, value: str | None) -> str | None:
        if value is not None:
            parse_duration(value)  # ValueError becomes a 422
        return value


class KeyCreated(BaseModel):
    """The new key; ``key`` is shown only here."""

    key: str
    principal: str
    roles: list[str]
    expires_at: datetime | None = None


@router.post("/keys", status_code=201, response_model=KeyCreated)
def create_key(
    body: KeyCreate,
    _: Principal = Depends(require_role(ADMIN)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> KeyCreated:
    """Create a key for a principal; ``expires_in`` limits its lifetime."""
    lifetime: timedelta | None = (
        None if body.expires_in is None else parse_duration(body.expires_in)
    )
    row = conn.execute(
        "SELECT core.create_api_key(%s, %s, %s)", (body.principal, list(body.roles), lifetime)
    ).fetchone()
    assert row is not None
    key: str = row[0]
    stored = conn.execute(
        "SELECT expires_at FROM core.api_keys WHERE key_sha256 = %s", (hash_key(key),)
    ).fetchone()
    conn.commit()
    return KeyCreated(
        key=key,
        principal=body.principal,
        roles=list(body.roles),
        expires_at=None if stored is None else stored[0],
    )


@router.delete("/keys/{key_sha256_hex}", status_code=204)
def revoke_key(
    key_sha256_hex: str,
    caller: Principal = Depends(require_role(ADMIN)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> Response:
    """Revoke a key now, by the hex sha256 of its plaintext.

    Goes through ``core.revoke_api_key_at``, so revoking the last active admin key is refused
    (409). 404 if the key is unknown or already ended.
    """
    if not _KEY_ID.fullmatch(key_sha256_hex):
        raise HTTPException(status_code=422, detail="key id must be 64 hex characters")
    try:
        conn.execute(
            "SELECT core.revoke_api_key_at(%s, NULL, NULL, %s, false)",
            (key_sha256_hex.lower(), f"api:{caller.name}"),
        )
        conn.commit()
    except (psycopg.errors.NoDataFound, psycopg.errors.ObjectNotInPrerequisiteState) as exc:
        conn.rollback()
        raise HTTPException(status_code=404, detail="unknown or already revoked key") from exc
    except psycopg.errors.RestrictViolation as exc:
        conn.rollback()
        raise HTTPException(
            status_code=409, detail="refusing to revoke the last active admin key"
        ) from exc
    return Response(status_code=204)
