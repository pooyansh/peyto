"""Run submission, reruns and run manifests.

A *run* is one attempt of a job (``core.runs``). Submitting creates the job; the worker's
claim creates the run. Official predict/evaluate jobs need ``service|admin``; every other
purpose needs ``modeler``.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Self
from uuid import UUID, uuid4

import psycopg
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import AwareDatetime, BaseModel, Field, model_validator

from peyto.api._specs_access import (
    ensure_origin_partition,
    load_spec,
    require_any,
    resolve_origin,
    spec_grid,
)
from peyto.api.deps import (
    ADMIN,
    MODELER,
    SERVICE,
    VIEWER,
    PlacementContext,
    Principal,
    get_conn,
    get_placement_context,
    get_principal,
    get_registry,
    require_role,
)
from peyto.jobqueue import STEP_TARGETS, job_key, reset_dead_jobs
from peyto.placement import PlacementError, pin_fit_image
from peyto.plugins.discovery import discover_plugins
from peyto.registry import (
    ALIAS_CHAMPION,
    ModelRegistry,
    PluginNotInstalled,
    RegistryError,
    VersionNotFound,
    runnable,
)
from peyto.registry.loader import tag_artifact
from peyto.registry.port import MODEL_IMAGE_TAG
from peyto.specs.model import ForecastSpec

__all__ = ["insert_job", "router"]

router = APIRouter()

OFFICIAL_ROLES = (SERVICE, ADMIN)
NEEDS_MODEL = ("predict", "evaluate")
FIT_KINDS = ("train", "backtest")
RunKind = Literal["backtest", "train", "predict", "evaluate"]
RunPurpose = Literal["official", "adhoc", "shadow", "dry_run"]


class RunCreate(BaseModel):
    """Request body of ``POST /v1/runs``.

    ``purpose`` defaults to ``adhoc`` when ``model_version`` is explicit or the kind is
    backtest/train, otherwise ``official`` (the champion).
    """

    spec: str
    version: Annotated[int, Field(ge=1)] | None = None
    kind: RunKind
    origin: AwareDatetime | None = None
    model_version: Annotated[int, Field(ge=1)] | None = None
    purpose: RunPurpose | None = None
    idempotency_key: Annotated[str, Field(min_length=1, max_length=200)] | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.purpose == "official" and self.model_version is not None:
            raise ValueError("an explicit model_version is an adhoc run, not official")
        if self.purpose == "official" and self.kind in ("backtest", "train"):
            raise ValueError(f"{self.kind} runs are never official")
        if self.purpose == "shadow" and self.model_version is None:
            raise ValueError("shadow runs require model_version")
        return self


class RerunCreate(BaseModel):
    """Optional body of ``POST /v1/runs/{id}:rerun``."""

    idempotency_key: Annotated[str, Field(min_length=1, max_length=200)] | None = None


class JobAccepted(BaseModel):
    """The job created (or reused) for a submission."""

    job_id: UUID
    reset: bool = False  # an official job that had FAILED or been CANCELLED was reset to PENDING


class RunManifest(BaseModel):
    """One run (attempt) with its recorded manifest."""

    run_id: UUID
    job_id: UUID
    attempt: int
    as_of: datetime
    started_at: datetime
    finished_at: datetime | None
    outcome: str | None
    manifest: dict[str, Any]


def insert_job(conn: psycopg.Connection[Any], **values: Any) -> UUID:
    """Insert a ``core.jobs`` row, or return the id of the row owning ``idempotency_key``."""
    cols = ", ".join(values)
    marks = ", ".join(["%s"] * len(values))
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"INSERT INTO core.jobs ({cols}) VALUES ({marks})"
            " ON CONFLICT (idempotency_key) DO NOTHING RETURNING id",
            tuple(values.values()),
        )
        row = cur.fetchone()
        if row is None:
            cur.execute(
                "SELECT id FROM core.jobs WHERE idempotency_key = %s",
                (values["idempotency_key"],),
            )
            row = cur.fetchone()
    assert row is not None
    job_id: UUID = row["id"]
    return job_id


class Conflict(Exception):
    """A submission refused with 409 and machine-readable reasons."""

    def __init__(self, detail: str, reasons: list[str] | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        self.reasons = reasons or []


def _purpose(body: RunCreate) -> RunPurpose:
    if body.purpose is not None:
        return body.purpose
    if body.model_version is not None or body.kind in ("backtest", "train"):
        return "adhoc"
    return "official"


def _resolve_model(
    body: RunCreate,
    spec: ForecastSpec,
    purpose: str,
    registry: ModelRegistry,
    placement: PlacementContext,
) -> int | None:
    """Pick the model version and check it can run; None when the kind needs no model."""
    if body.kind not in NEEDS_MODEL:
        return body.model_version
    version = body.model_version
    if version is None:
        version = registry.resolve(body.spec, ALIAS_CHAMPION)
        if version is None and body.kind == "predict":
            raise Conflict(f"no champion for spec {body.spec!r}")
    if version is None:
        return None
    try:
        info = registry.get_version(body.spec, version)
        # A version trained in a model image runs in that image: it need not load here.
        artifact = (
            tag_artifact(info)
            if info.tags.get(MODEL_IMAGE_TAG)
            else registry.load(body.spec, version).artifact
        )
    except VersionNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PluginNotInstalled as exc:
        raise Conflict("model version is not runnable", [str(exc)]) from exc
    except RegistryError as exc:
        raise Conflict("model version cannot be loaded", [str(exc)]) from exc
    problems = runnable(
        info,
        artifact,
        installed=discover_plugins(),
        horizon_requested=spec.horizon.steps,
        catalog=placement.catalog,
        container_backend=placement.container_backend,
    )
    if problems:
        raise Conflict("model version is not runnable", problems)
    return version


def _fit_payload(
    body: RunCreate, spec: ForecastSpec, placement: PlacementContext
) -> dict[str, Any]:
    """The ``payload`` column of a train or backtest job: the image its fit runs in, pinned now.

    Empty for in-process fits and for other kinds; a rerun copies the payload, so it keeps the
    image. Raises ``HTTPException`` 422 when the spec needs a container and none can run it.
    """
    if body.kind not in FIT_KINDS:
        return {}
    try:
        image = pin_fit_image(
            spec,
            placement.catalog,
            placement.profiles,
            container_backend=placement.container_backend,
        )
    except PlacementError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {} if image is None else {"payload": Jsonb({"fit_image": str(image)})}


def _key(body: RunCreate, purpose: RunPurpose, origin: datetime) -> str:
    request_id = f"{body.spec}:{body.idempotency_key or uuid4()}"
    if purpose == "official":
        return job_key(purpose="official", spec=body.spec, kind=body.kind, origin=origin)
    if purpose == "dry_run":
        return job_key(purpose="dry_run", request_id=request_id)
    if body.model_version is not None and purpose in ("adhoc", "shadow"):
        return job_key(
            purpose=purpose,
            spec=body.spec,
            kind=body.kind,
            origin=origin,
            version=body.model_version,
        )
    # backtest/train have no model yet: one job per request
    return f"adhoc:{body.spec}:{body.kind}:{origin.isoformat()}:req:{request_id}"


@router.post("/runs", status_code=202, response_model=JobAccepted)
def post_run(
    body: RunCreate,
    principal: Principal = Depends(get_principal),
    conn: psycopg.Connection[Any] = Depends(get_conn),
    registry: ModelRegistry = Depends(get_registry),
    placement: PlacementContext = Depends(get_placement_context),
) -> JobAccepted | JSONResponse:
    """Submit one job. Official runs resolve the champion; an explicit version is ad hoc."""
    purpose = _purpose(body)
    require_any(principal, OFFICIAL_ROLES if purpose == "official" else (MODELER,))
    stored, spec = load_spec(conn, body.spec, body.version)
    grid = spec_grid(conn, spec)
    origin = resolve_origin(grid, spec.time.data_lag, body.origin, datetime.now(UTC))
    try:
        model_version = _resolve_model(body, spec, purpose, registry, placement)
    except Conflict as exc:
        return JSONResponse(status_code=409, content={"detail": exc.detail, "reasons": exc.reasons})
    key = _key(body, purpose, origin)
    replay = conn.execute("SELECT 1 FROM core.jobs WHERE idempotency_key = %s", (key,)).fetchone()
    # An idempotent replay keeps its job and image: never place it again.
    payload = {} if replay else _fit_payload(body, spec, placement)
    with conn.transaction():
        if purpose == "official" and body.kind == "predict":
            ensure_origin_partition(conn, body.spec, origin)
        job_id = insert_job(
            conn,
            queue=STEP_TARGETS[body.kind][1],
            kind=body.kind,
            spec_name=body.spec,
            spec_version=stored.version,
            origin=origin,
            purpose=purpose,
            model_version=model_version,
            idempotency_key=key,
            submitted_by=principal.name,
            **payload,
        )
        reset = purpose == "official" and _reset_if_dead(conn, job_id)
    conn.commit()
    return JobAccepted(job_id=job_id, reset=reset)


def _reset_if_dead(conn: psycopg.Connection[Any], job_id: UUID) -> bool:
    """Give a FAILED/CANCELLED official job a fresh budget, as a chain resend does."""
    with conn.cursor(row_factory=dict_row) as cur:
        return bool(reset_dead_jobs(cur, [job_id]))


@router.post("/runs/{run_id}:rerun", status_code=202, response_model=JobAccepted)
def rerun(
    run_id: UUID,
    body: RerunCreate | None = None,
    principal: Principal = Depends(require_role(MODELER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> JobAccepted:
    """Reproduce a run: same spec version, origin and model, reading at the recorded ``as_of``."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT r.as_of, r.manifest, j.queue, j.kind, j.spec_name, j.spec_version, j.origin,"
            " j.model_version, j.image_tag, j.payload"
            " FROM core.runs r JOIN core.jobs j ON j.id = r.job_id WHERE r.id = %s",
            (run_id,),
        )
        run = cur.fetchone()
    if run is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    idem = body.idempotency_key if body and body.idempotency_key else str(uuid4())
    model_version = run["model_version"]
    if model_version is None:
        model_version = run["manifest"].get("model_version")
    with conn.transaction():
        job_id = insert_job(
            conn,
            queue=run["queue"],
            kind=run["kind"],
            spec_name=run["spec_name"],
            spec_version=run["spec_version"],
            origin=run["origin"],
            as_of=run["as_of"],
            pin_as_of=True,
            purpose="rerun",
            model_version=model_version if isinstance(model_version, int) else None,
            image_tag=run["image_tag"],
            payload=Jsonb(run["payload"]),
            idempotency_key=job_key(purpose="rerun", request_id=f"{run_id}:{idem}"),
            submitted_by=principal.name,
        )
    conn.commit()
    return JobAccepted(job_id=job_id)


@router.get("/runs/{run_id}/manifest", response_model=RunManifest)
def get_manifest(
    run_id: UUID,
    _: Principal = Depends(require_role(VIEWER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> RunManifest:
    """The manifest recorded for one run (attempt)."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT id AS run_id, job_id, attempt, as_of, started_at, finished_at, outcome,"
            " manifest FROM core.runs WHERE id = %s",
            (run_id,),
        )
        row = cur.fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    return RunManifest(**row)


class RunMetrics(BaseModel):
    """Backtest scorecard of one run: aggregate metrics of the attempt, and the champion's."""

    run_id: UUID
    job_id: UUID
    attempt: int
    spec: str
    spec_version: int
    model_version: int | None
    origins: list[datetime]
    metrics: dict[str, Any]
    champion_version: int | None
    champion_metrics: dict[str, Any] | None
    created_at: datetime


@router.get("/runs/{run_id}/metrics", response_model=RunMetrics)
def get_run_metrics(
    run_id: UUID,
    _: Principal = Depends(require_role(VIEWER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> RunMetrics:
    """Backtest metrics of one run (404 if the run is unknown or is not a backtest)."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT job_id, attempt FROM core.runs WHERE id = %s", (run_id,))
        run = cur.fetchone()
        if run is None:
            raise HTTPException(status_code=404, detail=f"run {run_id} not found")
        cur.execute(
            "SELECT job_id, attempt, spec, spec_version, model_version, origins, metrics,"
            " champion_version, champion_metrics, created_at FROM forecast.backtests"
            " WHERE job_id = %s AND attempt = %s",
            (run["job_id"], run["attempt"]),
        )
        row = cur.fetchone()
    conn.rollback()
    if row is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} has no backtest metrics")
    return RunMetrics(run_id=run_id, **row)
