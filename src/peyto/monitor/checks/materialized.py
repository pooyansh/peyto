"""The last successful materialize, as the freshness and skew checks read it."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import psycopg

from peyto.timegrid import to_utc

__all__ = ["Materialized", "last_materialize"]

# The newest succeeded run supplies as_of; materialized_to is the furthest any succeeded run
# reached (materialize is cross-spec, so there is one answer for every spec).
_LAST_MATERIALIZE_SQL = (
    "SELECT (array_agg(r.as_of ORDER BY r.finished_at DESC))[1],"
    " max((r.manifest->>'materialized_to')::timestamptz)"
    "  FROM core.runs r JOIN core.jobs j ON j.id = r.job_id"
    " WHERE j.kind = 'materialize' AND j.state = 'SUCCEEDED' AND r.outcome = 'SUCCEEDED'"
    "   AND r.manifest ? 'materialized_to'"
)


@dataclass(frozen=True)
class Materialized:
    """What the online store was last built from.

    Attributes:
        materialized_to: The newest period end any successful materialize reached.
        as_of: The knowledge time the newest successful materialize read the offline store at.
    """

    materialized_to: datetime
    as_of: datetime


def last_materialize(conn: psycopg.Connection[Any]) -> Materialized | None:
    """The last successful materialize, or None when none ever succeeded."""
    row = conn.execute(_LAST_MATERIALIZE_SQL).fetchone()
    if row is None or row[0] is None or row[1] is None:
        return None
    return Materialized(materialized_to=to_utc(row[1]), as_of=row[0])
