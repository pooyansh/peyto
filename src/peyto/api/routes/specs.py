"""Spec routes: validate, register, read, and time previews (origins, run times, schedules)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from typing import Annotated, Any

import psycopg
import yaml
from anyio import to_thread
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ValidationError

from peyto.api.deps import (
    MODELER,
    VIEWER,
    Principal,
    get_catalog,
    get_conn,
    get_profile_names,
    require_role,
)
from peyto.api.schemas import Page
from peyto.plugins.catalog import PluginCatalog
from peyto.plugins.discovery import discover_plugins
from peyto.retrain import window_text
from peyto.schedules import RetrainRuleOut, Schedule, SchedulesOut
from peyto.specs.calendars import PostgresCalendarSource
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecInvalid, SpecNotFound, SpecStore, SpecVersion, parse_spec_yaml
from peyto.specs.validation import ValidationIssue, ValidationReport, validate_spec
from peyto.timegrid import (
    GridError,
    TimeGrid,
    build_grid,
    cron_times,
    require_aware,
    run_times,
    to_utc,
)

__all__ = ["router"]

router = APIRouter()
_STORE = SpecStore()

DEFAULT_PAGE = 50
MAX_PAGE = 200
MAX_ORIGINS = 1000
MAX_RUN_TIMES = 1000
MAX_ORIGIN_WINDOW = timedelta(days=366)
MAX_RUN_WINDOW = timedelta(days=31)
TICK_CRON = "* * * * *"
TICK_TIMEZONE = "UTC"


class IssueOut(BaseModel):
    """One validation finding."""

    layer: int
    path: str
    message: str


class ValidationOut(BaseModel):
    """Result of a dry-run validation."""

    valid: bool
    errors: list[IssueOut]
    warnings: list[IssueOut]


class Registered(BaseModel):
    """Result of registering a spec."""

    name: str
    version: int
    content_hash: str
    created: bool


class SpecSummary(BaseModel):
    """A stored spec version without its content."""

    name: str
    version: int
    content_hash: str
    submitted_by: str | None
    created_at: datetime


class SpecDetail(SpecSummary):
    """A stored spec version with its content."""

    content: dict[str, Any]


class OriginsOut(Page[datetime]):
    """Period starts of a spec's grid."""


class RuleTimes(BaseModel):
    """Due instants (UTC) of one run rule."""

    name: str
    kind: str
    times: list[datetime]
    truncated: bool = False


def _issues(items: Sequence[ValidationIssue]) -> list[IssueOut]:
    return [IssueOut(layer=i.layer, path=i.path, message=i.message) for i in items]


def _report_out(report: ValidationReport) -> ValidationOut:
    return ValidationOut(
        valid=report.ok, errors=_issues(report.issues), warnings=_issues(report.warnings)
    )


def _structure_issues(exc: ValidationError) -> list[IssueOut]:
    return [
        IssueOut(layer=1, path=".".join(str(p) for p in e["loc"]), message=e["msg"])
        for e in exc.errors()
    ]


def _invalid(errors: list[IssueOut], warnings: list[IssueOut] | None = None) -> JSONResponse:
    body = {
        "detail": "spec is invalid",
        "reasons": [f"{e.path}: {e.message}" for e in errors],
        "errors": [e.model_dump() for e in errors],
        "warnings": [w.model_dump() for w in warnings or []],
    }
    return JSONResponse(status_code=422, content=body)


_modeler = require_role(MODELER)


def _parse_text(raw: str, is_yaml: bool) -> Any:
    return parse_spec_yaml(raw) if is_yaml else json.loads(raw)


async def spec_document(request: Request, _: Principal = Depends(_modeler)) -> dict[str, Any]:
    """The request body as a mapping: YAML for ``Content-Type: *yaml*``, otherwise JSON.

    Depends on the role check so the body is neither read nor parsed for an unauthorised caller;
    parsing runs in a worker thread so a large document cannot stall the event loop. The body size
    is capped app-wide (``PEYTO_API_MAX_BODY_BYTES``).
    """
    raw = (await request.body()).decode("utf-8", errors="replace")
    is_yaml = "yaml" in request.headers.get("content-type", "")
    try:
        loaded = await to_thread.run_sync(_parse_text, raw, is_yaml)
    except (yaml.YAMLError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail=f"body is not valid spec text: {exc}") from exc
    if not isinstance(loaded, dict):
        raise HTTPException(status_code=422, detail="spec body must be a mapping")
    return loaded


def _to_summary(v: SpecVersion) -> SpecSummary:
    return SpecSummary(
        name=v.name,
        version=v.version,
        content_hash=v.content_hash.hex(),
        submitted_by=v.submitted_by,
        created_at=v.created_at,
    )


def _to_detail(v: SpecVersion) -> SpecDetail:
    return SpecDetail(**_to_summary(v).model_dump(), content=v.content)


def _get(conn: psycopg.Connection[Any], name: str, version: int | None = None) -> SpecVersion:
    try:
        found = _STORE.get(conn, name, version)
    except SpecNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    conn.rollback()
    return found


def _grid_of(conn: psycopg.Connection[Any], spec: ForecastSpec) -> TimeGrid:
    try:
        grid = build_grid(spec.time.grid, spec.time.timezone, PostgresCalendarSource(conn))
    except (GridError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"spec grid cannot be built: {exc}") from exc
    conn.rollback()
    return grid


def _window(start: datetime, end: datetime, limit: timedelta) -> tuple[datetime, datetime]:
    try:
        require_aware(start, end)
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail="start and end must carry a UTC offset"
        ) from exc
    start, end = to_utc(start), to_utc(end)
    if end <= start:
        raise HTTPException(status_code=422, detail="end must be after start")
    if end - start > limit:
        raise HTTPException(status_code=422, detail=f"window is limited to {limit.days} days")
    return start, end


@router.post("/specs:validate", response_model=ValidationOut)
def validate_only(
    document: dict[str, Any] = Depends(spec_document),
    _: Principal = Depends(_modeler),
    conn: psycopg.Connection[Any] = Depends(get_conn),
    catalog: PluginCatalog = Depends(get_catalog),
    profiles: frozenset[str] = Depends(get_profile_names),
) -> ValidationOut:
    """Dry run of all validation layers; nothing is written."""
    try:
        spec = ForecastSpec.model_validate(document)
    except ValidationError as exc:
        return ValidationOut(valid=False, errors=_structure_issues(exc), warnings=[])
    report = validate_spec(
        spec,
        plugins=discover_plugins(),
        calendars=PostgresCalendarSource(conn),
        catalog=catalog,
        compute_profiles=profiles,
    )
    conn.rollback()
    return _report_out(report)


@router.post("/specs", response_model=Registered, status_code=201)
def register(
    document: dict[str, Any] = Depends(spec_document),
    principal: Principal = Depends(_modeler),
    conn: psycopg.Connection[Any] = Depends(get_conn),
    catalog: PluginCatalog = Depends(get_catalog),
    profiles: frozenset[str] = Depends(get_profile_names),
) -> Registered | JSONResponse:
    """Register a spec: 201 for a new version, 200 when identical content already exists."""
    try:
        spec = ForecastSpec.model_validate(document)
    except ValidationError as exc:
        return _invalid(_structure_issues(exc))
    plugins = discover_plugins()
    calendars = PostgresCalendarSource(conn)
    try:
        report = validate_spec(
            spec, plugins=plugins, calendars=calendars, catalog=catalog, compute_profiles=profiles
        )
        if not report.ok:
            raise SpecInvalid(report)
        result = _STORE.register(
            conn,
            spec,
            submitted_by=principal.name,
            plugins=plugins,
            calendars=calendars,
            catalog=catalog,
            compute_profiles=profiles,
        )
        conn.commit()
    except SpecInvalid as exc:
        conn.rollback()
        return _invalid(_issues(exc.report.issues), _issues(exc.report.warnings))
    version = result.version
    out = Registered(
        name=version.name,
        version=version.version,
        content_hash=version.content_hash.hex(),
        created=result.created,
    )
    if result.created:
        return out
    return JSONResponse(status_code=200, content=out.model_dump())


@router.get("/specs", response_model=Page[SpecSummary])
def list_specs(
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = DEFAULT_PAGE,
    cursor: str | None = None,
    _: Principal = Depends(require_role(VIEWER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> Page[SpecSummary]:
    """Latest version of every spec, by name, keyset-paged on the name."""
    everything = _STORE.list(conn)
    conn.rollback()
    rest = [v for v in everything if cursor is None or v.name > cursor]
    page = rest[:limit]
    more = len(rest) > limit
    return Page(items=[_to_summary(v) for v in page], next_cursor=page[-1].name if more else None)


@router.get("/specs/{name}", response_model=SpecDetail)
def get_spec(
    name: str,
    _: Principal = Depends(require_role(VIEWER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> SpecDetail:
    """The latest version of a spec."""
    return _to_detail(_get(conn, name))


@router.get("/specs/{name}/versions/{version}", response_model=SpecDetail)
def get_spec_version(
    name: str,
    version: int,
    _: Principal = Depends(require_role(VIEWER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> SpecDetail:
    """One stored version of a spec."""
    return _to_detail(_get(conn, name, version))


@router.get("/specs/{name}/origins", response_model=OriginsOut)
def origins(
    name: str,
    start: datetime,
    end: datetime,
    cursor: datetime | None = None,
    _: Principal = Depends(require_role(VIEWER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> OriginsOut:
    """Period starts of the spec's grid in ``[start, end)``, at most 1000 per page."""
    start, end = _window(start, end, MAX_ORIGIN_WINDOW)
    spec = _get(conn, name).to_spec()
    grid = _grid_of(conn, spec)
    try:
        first = to_utc(cursor) if cursor is not None else start
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"cursor: {exc}") from exc
    starts = [p.start for p in grid.periods(first, end) if first <= p.start < end]
    page = starts[:MAX_ORIGINS]
    more = len(starts) > MAX_ORIGINS
    return OriginsOut(items=page, next_cursor=starts[MAX_ORIGINS].isoformat() if more else None)


def _rule_times(
    spec: ForecastSpec, grid: TimeGrid, start: datetime, end: datetime
) -> list[RuleTimes]:
    out: list[RuleTimes] = []
    for rule in spec.time.runs:
        if rule.cron is not None:
            times = cron_times(rule.cron, spec.time.timezone, start, end, limit=MAX_RUN_TIMES + 1)
            kind = "cron"
        else:
            times = run_times(grid, spec.time.data_lag, start, end)
            kind = "period"
        out.append(
            RuleTimes(
                name=rule.name,
                kind=kind,
                times=list(times[:MAX_RUN_TIMES]),
                truncated=len(times) > MAX_RUN_TIMES,
            )
        )
    return out


@router.get("/specs/{name}/run_times", response_model=list[RuleTimes])
def spec_run_times(
    name: str,
    start: datetime,
    end: datetime,
    _: Principal = Depends(require_role(VIEWER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> list[RuleTimes]:
    """Due instants (UTC) of every run rule in ``[start, end)``; window at most 31 days."""
    start, end = _window(start, end, MAX_RUN_WINDOW)
    spec = _get(conn, name).to_spec()
    grid = _grid_of(conn, spec)
    return _rule_times(spec, grid, start, end)


def _calendar_days(conn: psycopg.Connection[Any], spec: ForecastSpec) -> dict[str, list[date]]:
    """Listed days of the spec's calendar grid (none for other grids or an unknown calendar)."""
    name = spec.time.grid.get("calendar")
    if spec.time.grid.get("kind") != "calendar" or not isinstance(name, str):
        return {}
    try:
        return {name: list(PostgresCalendarSource(conn).days(name))}
    except GridError:
        return {}


def _schedule_entries(spec: ForecastSpec) -> list[Schedule]:
    name = spec.metadata.name
    common: dict[str, Any] = {
        "spec": name,
        "grid": spec.time.grid,
        "grid_timezone": spec.time.timezone,
        "data_lag": spec.time.data_lag,
    }
    entries: list[Schedule] = []
    for rule in spec.time.runs:
        tick = rule.cron is None  # on: period -> the scheduler ticks every minute
        entries.append(
            Schedule(
                name=rule.name,
                cron=TICK_CRON if rule.cron is None else rule.cron,
                timezone=TICK_TIMEZONE if tick else spec.time.timezone,
                steps=tuple(rule.steps),
                tick=tick,
                kind="run",
                **common,
            )
        )
    for retrain in spec.retrain or []:
        if retrain.cron is None:  # decay triggers are fired by monitoring, not a scheduler
            continue
        entries.append(
            Schedule(
                name=retrain.name,
                cron=retrain.cron,
                timezone=spec.time.timezone,
                steps=("retrain",),
                tick=False,
                kind="retrain",
                retrain=RetrainRuleOut(
                    rule=retrain.name,
                    strategy=retrain.strategy,
                    promotion=retrain.promotion,
                    budget=retrain.budget,
                    replay=retrain.replay,
                    window=window_text(retrain.window),
                ),
                **common,
            )
        )
    return entries


def _schedules_etag(versions: Sequence[SpecVersion], calendars: dict[str, list[date]]) -> str:
    """A strong validator of the answer: the latest spec versions and the calendar days."""
    digest = hashlib.sha256()
    for v in versions:
        digest.update(f"{v.name}:{v.version}:{v.content_hash.hex()}\n".encode())
    digest.update(json.dumps(calendars, sort_keys=True, default=str).encode())
    return f'"{digest.hexdigest()}"'


@router.get("/schedules", response_model=SchedulesOut)
def schedules(
    request: Request,
    spec: str | None = Query(default=None, description="only this spec's entries"),
    _: Principal = Depends(require_role(VIEWER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> SchedulesOut | Response:
    """Run and retrain cron rules of every spec's latest version, in a scheduler-neutral form.

    The calendars of every grid come once, in a top-level map. The answer has an ``ETag`` (the
    latest spec versions and calendar days); a request with a matching ``If-None-Match`` gets
    ``304`` and no body, so a scheduler polling every minute transfers nothing while specs are
    unchanged.
    """
    latest = [v for v in _STORE.list(conn) if spec is None or v.name == spec]
    specs = [v.to_spec() for v in latest]
    calendars: dict[str, list[date]] = {}
    for s in specs:
        calendars.update(_calendar_days(conn, s))
    conn.rollback()
    etag = _schedules_etag(latest, calendars)
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag})
    body = SchedulesOut(
        calendars=calendars, schedules=[e for s in specs for e in _schedule_entries(s)]
    )
    return JSONResponse(content=jsonable_encoder(body), headers={"ETag": etag})
