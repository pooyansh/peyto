"""Idempotency keys for queue jobs (doc: "Postgres is the job queue").

Keys make repeated submissions collapse onto one job: one official run per spec and
origin, one ad hoc/shadow run per version, one materialize per scope and trigger, and
one rerun/dry run per request.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, cast

from peyto.timegrid.period import to_utc

__all__ = ["job_key"]

Purpose = Literal["official", "adhoc", "shadow", "materialize", "rerun", "dry_run"]

# Required arguments per purpose; every other argument is forbidden so a key can never
# be silently weakened (e.g. an official key that forgot its origin) or carry parts the
# doc's table does not define (e.g. a spec on a cross-spec materialize).
_REQUIRED: dict[str, tuple[str, ...]] = {
    "official": ("spec", "kind", "origin"),
    "adhoc": ("spec", "kind", "origin", "version"),
    "shadow": ("spec", "kind", "origin", "version"),
    "materialize": ("scope", "trigger"),
    "rerun": ("request_id",),
    "dry_run": ("request_id",),
}


def job_key(
    *,
    purpose: Purpose,
    spec: str | None = None,
    kind: str | None = None,
    origin: datetime | None = None,
    version: int | None = None,
    scope: str | None = None,
    trigger: str | None = None,
    request_id: str | None = None,
    rule: str | None = None,
) -> str:
    """Build the idempotency key for a job, per the doc's key table.

    Shapes: ``official:<spec>:<kind>:<origin>:champion``,
    ``<purpose>:<spec>:<kind>:<origin>:v<N>`` (adhoc/shadow),
    ``materialize:<scope>:<trigger>``, ``<purpose>:<request id>`` (rerun/dry_run). An official
    key may carry the run rule that fired it: ``official:<spec>:<rule>:<kind>:<origin>:champion``.
    The origin is normalised to UTC, so equal instants in any zone give the same key.

    Raises:
        ValueError: If the purpose is unknown, a required argument is missing, a
            forbidden argument is supplied, the origin is naive, or version < 1.
    """
    if purpose not in _REQUIRED:
        raise ValueError(f"unknown purpose {purpose!r}; expected one of {sorted(_REQUIRED)}")
    args: dict[str, object] = {
        "spec": spec,
        "kind": kind,
        "origin": origin,
        "version": version,
        "scope": scope,
        "trigger": trigger,
        "request_id": request_id,
        "rule": rule,
    }
    required = _REQUIRED[purpose]
    missing = [name for name in required if args[name] is None]
    if missing:
        raise ValueError(f"purpose {purpose!r} requires {', '.join(missing)}")
    allowed = (*required, "rule") if purpose == "official" else required
    forbidden = [name for name, value in args.items() if name not in allowed and value is not None]
    if forbidden:
        raise ValueError(f"purpose {purpose!r} does not accept {', '.join(forbidden)}")
    if version is not None and version < 1:
        raise ValueError(f"version must be >= 1, got {version}")
    if purpose == "materialize":
        return f"materialize:{scope}:{trigger}"
    if purpose in ("rerun", "dry_run"):
        return f"{purpose}:{request_id}"
    # Validation above guarantees spec/kind/origin are set for the remaining purposes.
    origin_iso = to_utc(cast("datetime", origin)).isoformat()
    suffix = "champion" if purpose == "official" else f"v{version}"
    scope = spec if rule is None else f"{spec}:{rule}"  # I-28: an official key may name its rule
    return f"{purpose}:{scope}:{kind}:{origin_iso}:{suffix}"
