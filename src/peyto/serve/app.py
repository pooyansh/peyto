"""Application factory and ``peyto-serve`` entry point (port 8001)."""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from typing import Annotated, Any

import psycopg
from fastapi import APIRouter, BackgroundTasks, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from psycopg_pool import ConnectionPool
from pydantic import AwareDatetime, BaseModel, Field

from peyto.api._specs_access import require_any
from peyto.api.deps import MODELER, VIEWER, Principal, connect_kwargs, require_role
from peyto.api.instance import add_instance_header
from peyto.config.secrets import resolve_or_exit
from peyto.features.errors import OnlineDataError, OnlineStoreUnavailable
from peyto.features.factory import build_feast_store
from peyto.features.online import FeastOnlineSource, OnlineFeatureSource
from peyto.promotion.champion import DbChampionRegistry, champion_lookup_from_pool
from peyto.registry import ReadOnlyRegistry, build_registry, check_registry_settings
from peyto.serve.auth import PrincipalCache, get_principal
from peyto.serve.forecast import (
    Clock,
    OnlineForecast,
    OnlineStale,
    SanityFailed,
    TooManySeries,
    online_forecast,
)
from peyto.serve.key_events import KeyEventListener
from peyto.serve.models import (
    LoadedModel,
    ModelCache,
    ServedSpec,
    UnknownSpec,
    VersionNotServed,
    postgres_spec_lister,
    postgres_spec_loader,
    registry_loader,
)
from peyto.serve.requests_log import RequestLog, RequestRecord, postgres_request_log
from peyto.serve.settings import ServeSettings
from peyto.serve.target import TargetError
from peyto.timegrid import to_utc

__all__ = ["create_app", "main"]

_LOG = logging.getLogger(__name__)
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8001
POOL_MAX_SIZE = 4
PREFIX = "/v1/online"
HTTP_TOO_LARGE = 413
OVERRIDES_UNSUPPORTED = "overrides are not supported yet"


def _utc_now() -> datetime:
    return datetime.now(UTC)


class ForecastBody(BaseModel):
    """``POST /v1/online/forecast`` request."""

    spec: str
    series: Annotated[list[str], Field(min_length=1)]
    overrides: dict[str, dict[str, float]] | None = Field(
        default=None, description="Reserved: any non-empty value is rejected with 422 for now."
    )
    model_version: Annotated[int, Field(ge=1)] | None = None
    allow_stale: bool = False
    target: AwareDatetime | None = Field(
        default=None,
        description="Answer only the grid period that contains this time (timezone required).",
    )


class TargetPeriodOut(BaseModel):
    """The grid period a ``target`` fell in."""

    start: AwareDatetime
    end: AwareDatetime


class ForecastRowOut(BaseModel):
    """One forecast value."""

    series_id: str
    ds: AwareDatetime
    h: int
    mean: float
    quantiles: dict[str, float]


class ForecastOut(BaseModel):
    """``POST /v1/online/forecast`` response."""

    spec: str
    spec_version: int
    model_version: int
    origin: AwareDatetime
    as_of: AwareDatetime
    stale: bool
    rows: list[ForecastRowOut]


class TargetForecastOut(ForecastOut):
    """The response to a request with ``target``: the rows of one period, plus which period."""

    target_period: TargetPeriodOut
    h: int


class FeaturesOut(BaseModel):
    """``GET /v1/online/features`` response: the stored window of one series."""

    spec: str
    series_id: str
    window_end: AwareDatetime
    ds: list[AwareDatetime]
    y: list[float | None]


def _state(request: Request, name: str) -> Any:
    return getattr(request.app.state, name)


def get_clock(request: Request) -> Clock:
    """The app's clock (injected in tests; ``datetime.now(UTC)`` otherwise)."""
    clock: Clock = _state(request, "clock")
    return clock


def _out(result: OnlineForecast) -> ForecastOut | TargetForecastOut:
    common: dict[str, Any] = {
        "spec": result.spec,
        "spec_version": result.spec_version,
        "model_version": result.model_version,
        "origin": result.origin,
        "as_of": result.as_of,
        "stale": result.stale,
        "rows": [ForecastRowOut(**vars(r)) for r in result.rows],
    }
    if result.target_period is None or result.h is None:
        return ForecastOut(**common)
    period = TargetPeriodOut(start=result.target_period.start, end=result.target_period.end)
    return TargetForecastOut(**common, target_period=period, h=result.h)


def _check_served(settings: ServeSettings, cache: ModelCache, name: str) -> None:
    served = cache.serves(name) if settings.serve_all else name in settings.specs
    if not served:
        listing = "every stored spec" if settings.serve_all else str(list(settings.specs))
        exc = UnknownSpec(f"spec {name!r} is not served; served: {listing}")
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _serving(cache: ModelCache, spec: str, version: int | None) -> tuple[ServedSpec, LoadedModel]:
    """The spec and model of one cache snapshot; 503 without a champion, 409 for a stray version."""
    try:
        return cache.get_served(spec, version)
    except VersionNotServed as exc:
        if version is None:
            reason = cache.refusals().get(spec)
            detail = f"{exc}; {reason}" if reason else str(exc)
            raise HTTPException(status_code=503, detail=detail) from exc
        raise HTTPException(
            status_code=409, detail={"message": str(exc), "allowed": list(exc.allowed)}
        ) from exc


@contextmanager
def _online_errors() -> Iterator[None]:
    """Answer 503 when the online store fails and 500 when what it holds is malformed."""
    try:
        yield
    except OnlineStoreUnavailable as exc:
        _LOG.exception("online store failed")
        raise HTTPException(status_code=503, detail="online store unavailable") from exc
    except OnlineDataError as exc:
        _LOG.exception("online store returned malformed data")
        raise HTTPException(
            status_code=500, detail=f"online data does not fit the request: {exc}"
        ) from exc


def _log(request_log: RequestLog, record: RequestRecord) -> None:
    """Write the request log after the response; a failure is logged, never raised."""
    try:
        request_log(record)
    except Exception:
        _LOG.exception("could not log the online request (answer was still returned)")


router = APIRouter(prefix=PREFIX)


@router.post("/forecast", response_model=TargetForecastOut | ForecastOut)
def post_forecast(
    body: ForecastBody,
    request: Request,
    background: BackgroundTasks,
    principal: Principal = Depends(require_role(VIEWER, resolver=get_principal)),
    clock: Clock = Depends(get_clock),
) -> ForecastOut | TargetForecastOut:
    """Forecast the series at the newest complete origin with the champion (or a loaded version)."""
    if body.model_version is not None:
        require_any(principal, (MODELER,))
    if body.overrides and any(body.overrides.values()):
        raise HTTPException(status_code=422, detail=OVERRIDES_UNSUPPORTED)
    settings: ServeSettings = _state(request, "settings")
    series = tuple(dict.fromkeys(body.series))
    if len(series) > settings.max_series:
        exc = TooManySeries(len(series), settings.max_series)
        raise HTTPException(status_code=HTTP_TOO_LARGE, detail=str(exc))
    _check_served(settings, _state(request, "cache"), body.spec)
    served, model = _serving(_state(request, "cache"), body.spec, body.model_version)
    online: OnlineFeatureSource = _state(request, "online")
    try:
        with _online_errors():
            result = online_forecast(
                served,
                model,
                online,
                series=series,
                now=clock(),
                allow_stale=body.allow_stale,
                target=body.target,
            )
    except OnlineStale as exc:
        detail = {"message": str(exc), "origin": exc.origin.isoformat(), "stale": list(exc.stale)}
        raise HTTPException(status_code=409, detail=detail) from exc
    except TargetError as exc:
        problem = {
            "message": str(exc),
            "reason": exc.reason,
            "boundary": None if exc.boundary is None else to_utc(exc.boundary).isoformat(),
        }
        raise HTTPException(status_code=422, detail=problem) from exc
    except SanityFailed as exc:
        _LOG.error("online forecast refused: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    out = _out(result)
    record = RequestRecord(
        spec=result.spec,
        origin=result.origin,
        model_version=result.model_version,
        series=series,
        response=out.model_dump(mode="json"),
        target=body.target,
    )
    background.add_task(_log, _state(request, "request_log"), record)
    return out


@router.get("/features", response_model=FeaturesOut)
def get_features(
    request: Request,
    spec: str,
    series_id: Annotated[str, Query(min_length=1)],
    _: Principal = Depends(require_role(VIEWER, resolver=get_principal)),
) -> FeaturesOut:
    """The raw online window of one series (as stored, NaN shown as null)."""
    _check_served(_state(request, "settings"), _state(request, "cache"), spec)
    online: OnlineFeatureSource = _state(request, "online")
    with _online_errors():
        window = online.raw_windows([series_id]).get(series_id)
    if window is None:
        raise HTTPException(status_code=404, detail=f"no online features for {series_id!r}")
    return FeaturesOut(
        spec=spec,
        series_id=series_id,
        window_end=window.window_end,
        ds=[d for d in window.ds.to_pylist() if d is not None],
        y=[None if y is None or not math.isfinite(y) else y for y in window.y.to_pylist()],
    )


public_router = APIRouter()


@public_router.get("/healthz")
def healthz() -> dict[str, str]:
    """Liveness: the process is up."""
    return {"status": "ok"}


@public_router.get("/readyz")
def readyz(request: Request) -> JSONResponse:
    """Ready only when every served spec has a champion loaded and the online store answers."""
    cache: ModelCache = _state(request, "cache")
    online: OnlineFeatureSource = _state(request, "online")
    models = cache.ready()
    refused = cache.refusals()
    try:
        online.ping()
        store = True
    except Exception:
        _LOG.exception("online store does not answer")
        store = False
    ok = models and store
    return JSONResponse(
        status_code=200 if ok else 503,
        content={
            "status": "ready" if ok else "not ready",
            "models": models,
            "online_store": store,
            **({"refused": dict(refused)} if refused else {}),
        },
    )


def create_app(
    settings: ServeSettings | None = None,
    *,
    cache: ModelCache | None = None,
    online: OnlineFeatureSource | None = None,
    clock: Clock | None = None,
    request_log: RequestLog | None = None,
) -> FastAPI:
    """Create the serve application.

    The app owns one small connection pool to ``settings.dsn`` (opened at startup) that serves
    the API-key lookup, the request log and the spec loading of the cache refresh.

    Args:
        settings: Explicit settings; read from the environment when omitted.
        cache: A prebuilt spec and model cache (tests). When omitted the app builds one on the
            read-only registry, starts its refresh thread and stops it on shutdown.
        online: The online store reader; built from ``FEAST_PG_*`` when omitted.
        clock: Returns the current time; ``datetime.now(UTC)`` when omitted. Inject a fixed
            clock to reproduce a batch origin.
        request_log: Writes the request log; inserts into ``forecast.online_requests`` when
            omitted.

    Raises:
        ValueError: If the registry or Feast settings are invalid.
    """
    cfg = settings or ServeSettings.from_env()
    owned_cache = cache is None
    if owned_cache:
        check_registry_settings(cfg)
    pool: ConnectionPool[Any] = ConnectionPool(
        cfg.dsn, min_size=1, max_size=POOL_MAX_SIZE, kwargs=connect_kwargs(), open=False
    )

    principals = PrincipalCache()
    key_events = KeyEventListener(cfg.dsn, principals)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        pool.open()
        key_events.start()
        if owned_cache:
            registry = ReadOnlyRegistry(
                DbChampionRegistry(build_registry(cfg), champion_lookup_from_pool(pool))
            )
            app.state.cache = ModelCache(
                registry,
                () if cfg.serve_all else cfg.specs,
                postgres_spec_loader(pool),
                loader=registry_loader(registry, cfg.deps_check),
                preload=cfg.preload,
                spec_lister=postgres_spec_lister(pool) if cfg.serve_all else None,
            )
            app.state.cache.start(cfg.refresh_seconds)
        try:
            yield
        finally:
            key_events.stop()
            if owned_cache:
                app.state.cache.stop()
            pool.close()

    app = FastAPI(title="peyto serve", lifespan=lifespan)
    add_instance_header(app)
    app.state.settings = cfg
    app.state.cache = cache
    app.state.online = online if online is not None else FeastOnlineSource(build_feast_store())
    app.state.pool = pool
    app.state.principals = principals
    app.state.clock = clock or _utc_now
    app.state.request_log = request_log or postgres_request_log(pool)

    @app.exception_handler(psycopg.OperationalError)
    async def _db_down(_: Request, exc: psycopg.OperationalError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": "database unavailable"})

    app.include_router(public_router)
    app.include_router(router)
    return app


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point of ``peyto-serve``: serve the online endpoints with uvicorn."""
    resolve_or_exit()
    parser = argparse.ArgumentParser(prog="peyto-serve", description="peyto online serving")
    parser.add_argument("--host", default=os.environ.get("PEYTO_SERVE_HOST", DEFAULT_HOST))
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("PEYTO_SERVE_PORT", DEFAULT_PORT))
    )
    args = parser.parse_args(argv)
    import uvicorn

    try:
        app = create_app(ServeSettings.from_env())
    except ValueError as exc:
        print(f"peyto-serve: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    uvicorn.run(app, host=args.host, port=args.port)
