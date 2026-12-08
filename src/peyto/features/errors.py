"""Errors shared by the batch and online history readers."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

__all__ = ["OnlineDataError", "OnlineStoreUnavailable", "StaleHistory"]


class StaleHistory(Exception):
    """History does not end at the origin for some series (late load, or no data at all)."""

    def __init__(self, origin: datetime, stale: Sequence[str]) -> None:
        self.origin = origin
        self.stale = tuple(stale)
        super().__init__(f"history stale at origin {origin.isoformat()} for series: {self.stale}")


class OnlineStoreUnavailable(Exception):
    """The online store (Feast, its SQL registry or the database behind it) did not answer."""


class OnlineDataError(ValueError):
    """What the online store returned does not fit the request (wrong shape, bad timestamp)."""
