"""Official chains: create (tick-collapsing, idempotent) and read."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Self
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Response
from psycopg.rows import dict_row
from pydantic import AwareDatetime, BaseModel, Field, model_validator

from peyto.api._specs_access import (
    ensure_origin_partition,
    load_spec,
    period_end,
    spec_grid,
)
from peyto.api.deps import (
    ADMIN,
    SERVICE,
    VIEWER,
    PlacementContext,
    Principal,
    get_conn,
    get_placement_context,
    require_role,
)
from peyto.jobqueue import InvalidOriginError, create_chain, derive_chain_status
from peyto.jobqueue.chains import FIT_STEPS
from peyto.jobqueue.retrain import cron_chain_key, in_flight, retrain_payload
from peyto.placement import PlacementError, pin_fit_image
from peyto.specs.model import ForecastSpec, RetrainRule

__all__ = ["router"]

router = APIRouter()


RETRAIN_STEPS = frozenset({"backtest", "train"})


class RetrainParams(BaseModel):
    """Names the stored retrain rule a cron-fired ``backtest`` + ``train`` chain runs.

    Only ``rule`` counts: strategy, window, budget, replay and promotion are read from the
    spec's stored rule, so a client can neither change them nor fire a rule that has no
    ``cron``. Any other field of the request is ignored.
    """

    rule: Annotated[str, Field(min_length=1)]


class ChainCreate(BaseModel):
    """Request body of ``POST /v1/chains``.

    ``as_of`` is a fixed datetime, ``"at_run"`` (read at each claim) or omitted: a backfill
    (``origin``) then pins ``origin end + data_lag``; a scheduled tick reads at run time.
    ``retrain`` marks a cron retrain chain (steps ``backtest`` and ``train`` only): it is an
    ad hoc chain keyed by spec, rule and the instant, so each rule fires independently.
    """

    spec: str
    steps: Annotated[list[str], Field(min_length=1)]
    scheduled_at: AwareDatetime | None = None
    origin: AwareDatetime | None = None
    as_of: AwareDatetime | Literal["at_run"] | None = None
    materialize_trigger: str | None = None
    rule: str | None = Field(
        default=None, description="the on/cron run rule firing an official chain (I-28 key)"
    )
    retrain: RetrainParams | None = None

    @model_validator(mode="after")
    def _one_time(self) -> Self:
        if (self.scheduled_at is None) == (self.origin is None):
            raise ValueError("exactly one of scheduled_at or origin is required")
        if self.retrain is not None and not set(self.steps) <= RETRAIN_STEPS:
            raise ValueError("a retrain chain may only have the steps backtest and train")
        return self


class ChainCreated(BaseModel):
    """``created`` is False when the request collapsed onto an existing chain."""

    chain_id: UUID
    origin: datetime
    created: bool


class ChainStep(BaseModel):
    """One job of a chain."""

    job_id: UUID
    kind: str
    queue: str
    state: str
    attempts: int
    error: str | None


class ChainView(BaseModel):
    """A chain with its derived status and steps in order."""

    chain_id: UUID
    spec: str
    origin: datetime
    purpose: str
    status: str
    steps: list[ChainStep]


def _pin(conn: psycopg.Connection[Any], job_ids: tuple[UUID, ...], as_of: datetime | None) -> None:
    if as_of is None:
        return
    conn.execute(
        "UPDATE core.jobs SET as_of = %s, pin_as_of = true"
        " WHERE id = ANY(%s) AND state = 'PENDING' AND attempts = 0 AND kind <> 'materialize'",
        (as_of, list(job_ids)),
    )


def _stored_cron_rule(spec: ForecastSpec, name: str) -> RetrainRule:
    """The spec's retrain rule ``name``, which must have a ``cron`` (else 422)."""
    for rule in spec.retrain or []:
        if rule.name == name:
            if rule.cron is None:
                raise HTTPException(status_code=422, detail=f"retrain rule {name!r} has no cron")
            return rule
    raise HTTPException(status_code=422, detail=f"spec has no retrain rule {name!r}")


def _chain_kwargs(body: ChainCreate, spec: ForecastSpec, spec_version: int) -> dict[str, Any]:
    """The step, purpose and key arguments of ``create_chain`` for an official or retrain chain."""
    if body.retrain is None:
        return {"steps": body.steps, "rule": body.rule}
    rule = _stored_cron_rule(spec, body.retrain.rule)
    payload = retrain_payload(rule, "cron")
    instant = body.scheduled_at or body.origin
    assert instant is not None  # _one_time guarantees one of the two
    key = cron_chain_key(body.spec, rule.name, instant)
    return {
        "steps": {step: payload for step in body.steps},
        "purpose": "adhoc",
        "chain_key": key,
        "job_keys": {step: f"{key}:{step}" for step in body.steps},
        "spec_version": spec_version,
    }


def _fit_image(
    body: ChainCreate, spec: ForecastSpec, placement: PlacementContext
) -> Callable[[], str | None] | None:
    """How to pin the image the chain's fit steps run in; None when it has no fit step.

    Called only when the chain is created, so re-posting an existing chain never re-places it
    (its image may have been retired since). Raises ``PlacementError`` when called.
    """
    if not FIT_STEPS & set(body.steps):
        return None

    def pin() -> str | None:
        image = pin_fit_image(
            spec,
            placement.catalog,
            placement.profiles,
            container_backend=placement.container_backend,
        )
        return None if image is None else str(image)

    return pin


def _retrain_blocked(conn: psycopg.Connection[Any], body: ChainCreate, rule: RetrainRule) -> bool:
    """RET-5 across triggers: another retrain of the spec is in flight and this is a new chain.

    A repeat of the chain that is itself in flight is not blocked (it collapses, 200). The
    ledger row of a blocked fire is written as ``superseded`` / ``in_flight``.
    """
    instant = body.scheduled_at or body.origin
    assert instant is not None
    key = cron_chain_key(body.spec, rule.name, instant)
    if conn.execute("SELECT 1 FROM core.chains WHERE idempotency_key = %s", (key,)).fetchone():
        return False
    if not in_flight(conn, body.spec):
        return False
    conn.execute(
        "SELECT monitoring.record_cron_superseded(%s, %s, %s, %s)",
        (body.spec, rule.name, instant, rule.strategy),
    )
    return True


def _record_cron_retrain(
    conn: psycopg.Connection[Any], body: ChainCreate, rule: RetrainRule, chain_id: UUID
) -> None:
    """I-27: put a new cron retrain chain in the decay-retrain ledger.

    The monitor settles every ``triggered`` row whose train finished, so the cron retrain is
    auto-promoted (or not) by the same safe path as a decay retrain. The row is keyed by the
    scheduled instant, so each fire of a rule is its own row. It is written by
    ``monitoring.record_cron_retrain``, which accepts only a cron retrain chain.
    """
    instant = body.scheduled_at or body.origin
    conn.execute(
        "SELECT monitoring.record_cron_retrain(%s, %s, %s, %s, %s)",
        (body.spec, rule.name, instant, chain_id, rule.strategy),
    )


@router.post("/chains", response_model=ChainCreated, status_code=201)
def post_chain(
    body: ChainCreate,
    response: Response,
    principal: Principal = Depends(require_role(SERVICE, ADMIN)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
    placement: PlacementContext = Depends(get_placement_context),
) -> ChainCreated:
    """Create the official chain of a spec and origin; 200 when it collapsed onto one.

    A chain that fits a model (a ``backtest`` or ``train`` step) pins the image the fit runs in
    once, here: 422 when the spec needs a container and none can run it.
    """
    stored, spec = load_spec(conn, body.spec)
    grid = spec_grid(conn, spec)
    data_lag = spec.time.data_lag
    retrain_rule = _stored_cron_rule(spec, body.retrain.rule) if body.retrain else None
    if body.rule is not None and body.rule not in {r.name for r in spec.time.runs}:
        raise HTTPException(status_code=422, detail=f"spec has no run rule {body.rule!r}")
    fit_image = _fit_image(body, spec, placement)
    try:
        with conn.transaction():
            if retrain_rule is not None and _retrain_blocked(conn, body, retrain_rule):
                blocked = True
            else:
                blocked = False
        if blocked:
            conn.commit()  # keep the superseded ledger row
            raise HTTPException(
                status_code=409,
                detail="a retrain of this spec is already pending or running (RET-5)",
            )
        with conn.transaction():
            result = create_chain(
                conn,
                spec_name=body.spec,
                grid=grid,
                data_lag=data_lag,
                scheduled_at=body.scheduled_at,
                origin=body.origin,
                submitted_by=principal.name,
                trigger=body.materialize_trigger,
                derive_trigger=True,
                fit_image=fit_image,
                **_chain_kwargs(body, spec, stored.version),
            )
            row = conn.execute(
                "SELECT origin FROM core.chains WHERE id = %s", (result.chain_id,)
            ).fetchone()
            assert row is not None
            origin: datetime = row[0].astimezone(UTC)
            if result.created:
                ensure_origin_partition(conn, body.spec, origin)
                if isinstance(body.as_of, datetime):
                    pinned: datetime | None = body.as_of
                elif body.as_of is None and body.origin is not None:
                    pinned = period_end(grid, origin) + data_lag
                else:
                    pinned = None
                _pin(conn, result.job_ids, pinned)
                if retrain_rule is not None:
                    _record_cron_retrain(conn, body, retrain_rule, result.chain_id)
    except (InvalidOriginError, ValueError, PlacementError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    conn.commit()
    response.status_code = 201 if result.created else 200
    return ChainCreated(chain_id=result.chain_id, origin=origin, created=result.created)


@router.get("/chains/{chain_id}", response_model=ChainView)
def get_chain(
    chain_id: UUID,
    _: Principal = Depends(require_role(VIEWER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> ChainView:
    """A chain's derived status and its steps in order (jobs may sit on different queues)."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT id, spec_name, origin, purpose, job_ids FROM core.chains WHERE id = %s",
            (chain_id,),
        )
        chain = cur.fetchone()
        if chain is None:
            raise HTTPException(status_code=404, detail=f"chain {chain_id} not found")
        cur.execute(
            "SELECT j.id AS job_id, j.kind, j.queue, j.state, j.attempts, j.error"
            " FROM unnest(%s::uuid[]) WITH ORDINALITY AS u(id, ord)"
            " JOIN core.jobs j ON j.id = u.id ORDER BY u.ord",
            (chain["job_ids"],),
        )
        steps = [ChainStep(**r) for r in cur.fetchall()]
    status = derive_chain_status([s.state for s in steps]) if steps else "PENDING"
    return ChainView(
        chain_id=chain["id"],
        spec=chain["spec_name"],
        origin=chain["origin"],
        purpose=chain["purpose"],
        status=status,
        steps=steps,
    )
