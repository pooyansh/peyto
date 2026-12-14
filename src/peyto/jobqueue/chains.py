"""Chain creation: tick collapse, origin rules and idempotent resend.

The API (``api_role``) is the control plane: it inserts chains and jobs and resets
failed steps when a chain is resent. Workers never write these tables; every worker
state change goes through the fenced functions wrapped by ``client.py``.

Idempotency: the chain key is ``<purpose>:<spec>[:<rule>]:<origin>`` and job keys come from
``keys.py``. Repeated scheduler ticks inside one period derive the same origin and
collapse onto the same chain (``created=False``); resending resets failed steps with
a fresh retry budget while attempt numbers keep increasing, so fencing tokens are
never reused.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, cast
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from peyto.jobqueue.keys import Purpose, job_key
from peyto.timegrid.period import TimeGrid, last_complete, to_utc

__all__ = [
    "FIT_STEPS",
    "STEP_TARGETS",
    "ChainResult",
    "InvalidOriginError",
    "create_chain",
    "derive_chain_status",
    "reset_dead_jobs",
    "with_fit_image",
]

# step -> (job kind, queue)
STEP_TARGETS: dict[str, tuple[str, str]] = {
    "backtest": ("backtest", "experiment"),
    "train": ("train", "experiment"),
    "predict": ("predict", "inference"),
    "evaluate": ("evaluate", "monitoring"),
    "materialize": ("materialize", "inference"),
}

# Steps that fit a model: they carry the chain's ``fit_image``.
FIT_STEPS = frozenset({"backtest", "train"})

# Chain purposes that map onto job keys with spec + origin. rerun/dry_run are
# request-scoped (no chain); materialize is a step, not a chain purpose.
_CHAIN_PURPOSES = ("official", "adhoc", "shadow")


class InvalidOriginError(ValueError):
    """The submitted origin is not a period start of the spec's grid (API maps to 422)."""


@dataclass(frozen=True)
class ChainResult:
    """Outcome of create_chain: ``created=False`` means collapsed onto / resumed."""

    chain_id: UUID
    job_ids: tuple[UUID, ...]  # in step order
    created: bool


def create_chain(
    conn: psycopg.Connection[Any],
    *,
    spec_name: str,
    steps: Sequence[str] | Mapping[str, Mapping[str, Any]],
    grid: TimeGrid,
    data_lag: timedelta,
    scheduled_at: datetime | None = None,
    origin: datetime | None = None,
    purpose: str = "official",
    submitted_by: str | None = None,
    model_version: int | None = None,
    trigger: str | None = None,
    chain_key: str | None = None,
    job_keys: Mapping[str, str] | None = None,
    spec_version: int | None = None,
    rule: str | None = None,
    fit_image: str | Callable[[], str | None] | None = None,
    derive_trigger: bool = False,
) -> ChainResult:
    """Create (or resume) the chain for one spec and origin, one job per step.

    Exactly one of ``scheduled_at`` / ``origin`` is required. A scheduled tick derives
    its origin via ``last_complete(grid, scheduled_at, data_lag)``; a submitted origin
    (backfill) must be a period start of the grid. Each job depends on the previous
    step's job, so order holds across queues. A ``materialize`` step is cross-spec
    (``spec_name`` NULL on the job) and keyed by ``trigger`` instead of origin.

    Resend: an existing chain is resumed, not duplicated. SUCCEEDED/RUNNING/PENDING
    jobs are reused; FAILED/CANCELLED/UPSTREAM_FAILED jobs reset to PENDING with
    ``attempt_base = attempts`` and ``deferrals = 0`` — a fresh budget of exactly
    ``max_attempts`` while attempt numbers (fencing tokens) keep increasing.

    ``steps`` is a sequence of step names, or a mapping from step name to that step's job
    payload (in step order). ``chain_key`` replaces the derived chain key, and ``job_keys``
    (one idempotency key per step, computed by the caller) the derived job keys, for chains with
    their own identity, such as a decay retrain, which has no model version yet;
    ``spec_version`` pins the spec version the jobs run against. ``rule`` (official chains) is
    the run rule that fires the chain: it is part of the chain and job keys, so two rules on one
    origin keep separate chains (I-28); without it the keys are the rule-less legacy ones.

    ``derive_trigger`` lets a ``materialize`` step without ``trigger`` use the chain's resolved
    origin as its trigger, so every tick of one period maps to one materialize job.

    ``fit_image`` (a model image digest reference, absent for an in-process fit) goes into the
    payload of every ``backtest`` and ``train`` step, so the backtest that becomes a version's
    evidence ran in the environment that is trained. It may be a callable, called only when the
    chain is new: a resend of an existing chain keeps its jobs and never needs the placement.

    Raises:
        ValueError: If neither/both of scheduled_at/origin are given, steps are empty
            or unknown, the purpose is not official/adhoc/shadow, adhoc/shadow lacks
            model_version (and has no ``chain_key``), a materialize step lacks trigger, or
            ``job_keys`` does not name exactly the steps.
        InvalidOriginError: If a submitted origin is not a period start of the grid.
    """
    payloads: Mapping[str, Mapping[str, Any]] = steps if isinstance(steps, Mapping) else {}
    steps = list(steps)
    if (scheduled_at is None) == (origin is None):
        raise ValueError("exactly one of scheduled_at or origin is required")
    if not steps:
        raise ValueError("steps must not be empty")
    unknown = [step for step in steps if step not in STEP_TARGETS]
    if unknown:
        raise ValueError(f"unknown steps {unknown}; expected one of {sorted(STEP_TARGETS)}")
    if purpose not in _CHAIN_PURPOSES:
        raise ValueError(f"unknown chain purpose {purpose!r}; expected one of {_CHAIN_PURPOSES}")
    if purpose in ("adhoc", "shadow") and model_version is None and chain_key is None:
        raise ValueError(f"purpose {purpose!r} requires model_version")
    if "materialize" in steps and trigger is None and not derive_trigger:
        raise ValueError("a materialize step requires trigger")
    if job_keys is not None and set(job_keys) != set(steps):
        raise ValueError(
            f"job_keys must name exactly the steps {list(steps)}, got {list(job_keys)}"
        )

    if scheduled_at is not None:
        resolved = last_complete(grid, scheduled_at, data_lag).start
    else:
        assert origin is not None  # guaranteed by the exactly-one check above
        resolved = to_utc(origin)
        hit = grid.periods(resolved, resolved + timedelta(microseconds=1))
        if not hit or hit[0].start != resolved:
            raise InvalidOriginError(f"{resolved.isoformat()} is not a period start of the grid")

    if "materialize" in steps and trigger is None:
        trigger = resolved.isoformat()
    scope = spec_name if rule is None else f"{spec_name}:{rule}"
    chain_key = chain_key or f"{purpose}:{scope}:{resolved.isoformat()}"
    keys = [
        job_keys[step]
        if job_keys is not None
        else _default_job_key(
            step,
            purpose=purpose,
            spec_name=spec_name,
            origin=resolved,
            model_version=model_version,
            trigger=trigger,
            rule=rule,
        )
        for step in steps
    ]

    # One transaction so a chain never exists without its jobs, on autocommit and
    # non-autocommit connections alike. Concurrent identical submissions block on the
    # unique keys, then reuse the committed rows.
    with conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "INSERT INTO core.chains"
            " (spec_name, origin, scheduled_at, steps, purpose, idempotency_key, submitted_by)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s)"
            " ON CONFLICT (idempotency_key) DO NOTHING RETURNING id",
            (spec_name, resolved, scheduled_at, list(steps), purpose, chain_key, submitted_by),
        )
        row = cur.fetchone()
        created = row is not None
        if row is None:
            cur.execute("SELECT id FROM core.chains WHERE idempotency_key = %s", (chain_key,))
            existing = cur.fetchone()
            assert existing is not None  # the conflict means the chain exists
            chain_id: UUID = existing["id"]
        else:
            chain_id = row["id"]

        image = fit_image() if callable(fit_image) and created else fit_image
        if callable(image):
            image = None
        payloads = with_fit_image(payloads, steps, image)
        job_ids: list[UUID] = []
        for step, key in zip(steps, keys, strict=True):
            kind, queue = STEP_TARGETS[step]
            cur.execute(
                "INSERT INTO core.jobs"
                " (queue, kind, spec_name, origin, scheduled_at, purpose, model_version,"
                "  chain_id, depends_on, idempotency_key, submitted_by, spec_version, payload)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
                " ON CONFLICT (idempotency_key) DO NOTHING RETURNING id",
                (
                    queue,
                    kind,
                    None if step == "materialize" else spec_name,
                    resolved,
                    scheduled_at,
                    purpose,
                    model_version,
                    chain_id,
                    job_ids[-1:],  # previous step's job, or no dependency
                    key,
                    submitted_by,
                    None if step == "materialize" else spec_version,
                    Jsonb(dict(payloads.get(step, {}))),
                ),
            )
            row = cur.fetchone()
            if row is None:
                cur.execute("SELECT id FROM core.jobs WHERE idempotency_key = %s", (key,))
                existing = cur.fetchone()
                assert existing is not None  # the conflict means the job exists
                job_ids.append(existing["id"])
            else:
                job_ids.append(row["id"])

        # Resend: fresh budget for failed steps (also covers jobs reused from another
        # chain). Attempt numbers are never reset, so no fencing token is ever reused.
        reset_dead_jobs(cur, job_ids)
        cur.execute(
            "UPDATE core.chains SET steps = %s, job_ids = %s WHERE id = %s",
            (list(steps), job_ids, chain_id),
        )
    return ChainResult(chain_id=chain_id, job_ids=tuple(job_ids), created=created)


def with_fit_image(
    payloads: Mapping[str, Mapping[str, Any]], steps: Sequence[str], fit_image: str | None
) -> Mapping[str, Mapping[str, Any]]:
    """``payloads`` with ``fit_image`` added to every fit step (unchanged when it is None)."""
    if fit_image is None:
        return payloads
    pinned = {
        step: {**payloads.get(step, {}), "fit_image": fit_image}
        for step in steps
        if step in FIT_STEPS
    }
    return {**payloads, **pinned}


def reset_dead_jobs(cur: psycopg.Cursor[Any], job_ids: Sequence[UUID]) -> list[UUID]:
    """Reset FAILED/CANCELLED/UPSTREAM_FAILED jobs among ``job_ids`` to PENDING.

    The budget is fresh (``attempt_base = attempts``, ``deferrals = 0``) while attempt
    numbers keep increasing, so no fencing token is reused. Returns the ids reset.
    """
    cur.execute(
        "UPDATE core.jobs"
        " SET state = 'PENDING', attempt_base = attempts, deferrals = 0, preemptions = 0,"
        "     error = NULL, worker_id = NULL, heartbeat_at = NULL, not_before = NULL,"
        "     started_at = NULL, finished_at = NULL"
        " WHERE id = ANY(%s) AND state IN ('FAILED', 'CANCELLED', 'UPSTREAM_FAILED')"
        " RETURNING id",
        (list(job_ids),),
    )
    return [row["id"] for row in cur.fetchall()]


def _default_job_key(
    step: str,
    *,
    purpose: str,
    spec_name: str,
    origin: datetime,
    model_version: int | None,
    trigger: str | None,
    rule: str | None = None,
) -> str:
    if step == "materialize":
        return job_key(purpose="materialize", scope=spec_name, trigger=trigger)
    return job_key(
        purpose=cast("Purpose", purpose),
        spec=spec_name,
        kind=STEP_TARGETS[step][0],
        origin=origin,
        version=model_version if purpose in ("adhoc", "shadow") else None,
        rule=rule if purpose == "official" else None,
    )


def derive_chain_status(states: Sequence[str]) -> str:
    """Derive a chain's status from its jobs' states, in any order.

    SUCCEEDED only when every step succeeded; failures dominate cancellations,
    cancellations dominate running, everything else is PENDING.

    Raises:
        ValueError: If ``states`` is empty (a chain without jobs has no status).
    """
    if not states:
        raise ValueError("cannot derive the status of an empty chain")
    present = set(states)
    if present == {"SUCCEEDED"}:
        return "SUCCEEDED"
    if present & {"FAILED", "UPSTREAM_FAILED"}:
        return "FAILED"
    if "CANCELLED" in present:
        return "CANCELLED"
    if "RUNNING" in present:
        return "RUNNING"
    return "PENDING"
