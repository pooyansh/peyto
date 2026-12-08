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
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel, Field

from peyto.api.deps import MODELER, VIEWER, Principal, require_role
from peyto.features.errors import OnlineDataError, OnlineStoreUnavailable
from peyto.features.online import OnlineFeatureSource
from peyto.registry import ReadOnlyRegistry, build_registry, check_registry_settings
from peyto.serve.catalog import ServedSpec, SpecCatalog, UnknownSpec, postgres_loader
from peyto.serve.forecast import (
    Clock,
    OnlineForecast,
    OnlineStale,
    SanityFailed,
    TooManySeries,
    online_forecast,
)
from peyto.serve.models import ModelCache, VersionNotServed
from peyto.serve.requests_log import RequestLog, postgres_request_log
from peyto.serve.settings import ServeSettings
from peyto.serve.wiring import build_online_source

__all__ = ["create_app", "main"]

_LOG = logging.getLogger(__name__)
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8001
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


def _out(result: OnlineForecast) -> ForecastOut:
    return ForecastOut(
        spec=result.spec,
        spec_version=result.spec_version,
        model_version=result.model_version,
        origin=result.origin,
        as_of=result.as_of,
        stale=result.stale,
        rows=[ForecastRowOut(**vars(r)) for r in result.rows],
    )


def _served(catalog: SpecCatalog, name: str) -> ServedSpec:
    try:
        return catalog.get(name)
    except UnknownSpec as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        _LOG.exception("cannot load spec %r", name)
        raise HTTPException(status_code=503, detail=f"spec {name!r} unavailable") from exc


def _model(cache: ModelCache, spec: str, version: int | None) -> Any:
    try:
        return cache.get(spec, version)
    except VersionNotServed as exc:
        if version is None:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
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


def _log(request_log: RequestLog, result: OnlineForecast, series: tuple[str, ...]) -> None:
    try:
        request_log(result, series)
    except psycopg.Error:
        _LOG.exception("could not log the online request (answer is still returned)")


router = APIRouter(prefix=PREFIX)


@router.post("/forecast", response_model=ForecastOut)
def post_forecast(
    body: ForecastBody,
    request: Request,
    principal: Principal = Depends(require_role(VIEWER)),
    clock: Clock = Depends(get_clock),
) -> ForecastOut:
    """Forecast the series at the newest complete origin with the champion (or a loaded version)."""
    if body.model_version is not None and not principal.has_any((MODELER,)):
        raise HTTPException(status_code=403, detail=f"model_version requires the {MODELER} role")
    if body.overrides and any(body.overrides.values()):
        raise HTTPException(status_code=422, detail=OVERRIDES_UNSUPPORTED)
    settings: ServeSettings = _state(request, "settings")
    series = tuple(dict.fromkeys(body.series))
    if len(series) > settings.max_series:
        exc = TooManySeries(len(series), settings.max_series)
        raise HTTPException(status_code=HTTP_TOO_LARGE, detail=str(exc))
    served = _served(_state(request, "catalog"), body.spec)
    model = _model(_state(request, "cache"), body.spec, body.model_version)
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
            )
    except OnlineStale as exc:
        detail = {"message": str(exc), "origin": exc.origin.isoformat(), "stale": list(exc.stale)}
        raise HTTPException(status_code=409, detail=detail) from exc
    except SanityFailed as exc:
        _LOG.error("online forecast refused: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    _log(_state(request, "request_log"), result, series)
    return _out(result)


@router.get("/features", response_model=FeaturesOut)
def get_features(
    request: Request,
    spec: str,
    series_id: Annotated[str, Query(min_length=1)],
    _: Principal = Depends(require_role(VIEWER)),
) -> FeaturesOut:
    """The raw online window of one series (as stored, NaN shown as null)."""
    _served(_state(request, "catalog"), spec)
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
    try:
        online.ping()
        store = True
    except Exception:
        _LOG.exception("online store does not answer")
        store = False
    ok = models and store
    return JSONResponse(
        status_code=200 if ok else 503,
        content={"status": "ready" if ok else "not ready", "models": models, "online_store": store},
    )


def create_app(
    settings: ServeSettings | None = None,
    *,
    cache: ModelCache | None = None,
    online: OnlineFeatureSource | None = None,
    catalog: SpecCatalog | None = None,
    clock: Clock | None = None,
    request_log: RequestLog | None = None,
) -> FastAPI:
    """Create the serve application.

    Args:
        settings: Explicit settings; read from the environment when omitted.
        cache: A prebuilt model cache (tests). When omitted the app builds one on the
            read-only registry, starts its refresh thread and stops it on shutdown.
        online: The online store reader; built from ``FEAST_PG_*`` when omitted.
        catalog: Served specs; read through ``settings.dsn`` when omitted.
        clock: Returns the current time; ``datetime.now(UTC)`` when omitted. Inject a fixed
            clock to reproduce a batch origin.
        request_log: Writes the request log; inserts into ``forecast.online_requests`` when
            omitted.
    """
    cfg = settings or ServeSettings.from_env()
    owned_cache = cache is None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if owned_cache:
            registry = ReadOnlyRegistry(build_registry(cfg))
            app.state.cache = ModelCache(registry, cfg.specs, preload=cfg.preload)
            app.state.cache.start(cfg.refresh_seconds)
        try:
            yield
        finally:
            if owned_cache:
                app.state.cache.stop()

    app = FastAPI(title="peyto serve", lifespan=lifespan)
    app.state.settings = cfg
    app.state.cache = cache
    app.state.online = online if online is not None else build_online_source()
    app.state.catalog = (
        catalog
        if catalog is not None
        else SpecCatalog(cfg.specs, postgres_loader(cfg.dsn), ttl=cfg.refresh_seconds)
    )
    app.state.clock = clock or _utc_now
    app.state.request_log = request_log or postgres_request_log(cfg.dsn)

    @app.exception_handler(psycopg.OperationalError)
    async def _db_down(_: Request, exc: psycopg.OperationalError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": "database unavailable"})

    app.include_router(public_router)
    app.include_router(router)
    return app


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point of ``peyto-serve``: serve the online endpoints with uvicorn."""
    parser = argparse.ArgumentParser(prog="peyto-serve", description="peyto online serving")
    parser.add_argument("--host", default=os.environ.get("PEYTO_SERVE_HOST", DEFAULT_HOST))
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("PEYTO_SERVE_PORT", DEFAULT_PORT))
    )
    args = parser.parse_args(argv)
    import uvicorn

    try:
        settings = ServeSettings.from_env()
        check_registry_settings(settings)
        app = create_app(settings, online=build_online_source())
    except ValueError as exc:
        print(f"peyto-serve: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    uvicorn.run(app, host=args.host, port=args.port)
