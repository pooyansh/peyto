"""Response models shared by every router."""

from __future__ import annotations

from pydantic import BaseModel, Field

__all__ = ["Page", "Problem"]


class Page[T](BaseModel):
    """One page of a cursor-paginated list."""

    items: list[T]
    next_cursor: str | None = None


class Problem(BaseModel):
    """Error body: ``detail`` plus optional machine-readable ``reasons``."""

    detail: str
    reasons: list[str] = Field(default_factory=list)
