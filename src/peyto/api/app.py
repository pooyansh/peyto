"""Application factory and ``peyto-api`` entry point."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

import psycopg
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from peyto.api.deps import connect
from peyto.api.routes import chains, forecasts, jobs, keys, meta, models, runs, specs
from peyto.api.settings import ApiSettings
from peyto.promotion.service import reconcile_pending
from peyto.registry import FilesystemRegistry, ModelRegistry

__all__ = ["build_registry", "check_registry_settings", "create_app", "main"]

_LOG = logging.getLogger(__name__)
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
API_PREFIX = "/v1"


def check_registry_settings(settings: ApiSettings) -> None:
    """Check that the settings for the chosen registry are complete.

    Raises:
        ValueError: If a required registry setting is missing.
    """
    if settings.registry == "filesystem":
        if not settings.registry_root:
            raise ValueError("PEYTO_REGISTRY_ROOT is required for the filesystem registry")
    elif not settings.mlflow_tracking_uri:
        raise ValueError("MLFLOW_TRACKING_URI is required for the mlflow registry")


def build_registry(settings: ApiSettings) -> ModelRegistry:
    """Build the read-write registry named by the settings.

    Raises:
        ValueError: If the settings for the chosen registry are incomplete.
    """
    check_registry_settings(settings)
    if settings.registry == "filesystem":
        return FilesystemRegistry(settings.registry_root or "")
    from peyto.registry import MlflowRegistry

    assert settings.mlflow_tracking_uri is not None
    return MlflowRegistry(
        settings.mlflow_tracking_uri,
        settings.mlflow_registry_uri,
        settings.mlflow_artifact_root,
    )


def _reconcile(settings: ApiSettings, registry: ModelRegistry) -> None:
    try:
        with connect(settings.dsn) as conn:
            fixed = reconcile_pending(conn, registry)
            conn.commit()
        _LOG.info("startup reconcile closed %d pending promotion(s)", len(fixed))
    except (psycopg.Error, OSError) as exc:
        _LOG.error("startup reconcile skipped: %s", exc)
    except Exception:
        _LOG.exception("startup reconcile skipped: registry error (see /readyz)")


def create_app(
    settings: ApiSettings | None = None, registry: ModelRegistry | None = None
) -> FastAPI:
    """Create the API application.

    Args:
        settings: Explicit settings; read from the environment when omitted.
        registry: Optional prebuilt registry (tests); otherwise built from the settings.
    """
    cfg = settings or ApiSettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        reg = registry if registry is not None else build_registry(cfg)
        app.state.registry = reg
        if cfg.reconcile_on_startup:
            _reconcile(cfg, reg)
        try:
            yield
        finally:
            close = getattr(reg, "close", None)
            if registry is None and callable(close):
                close()

    app = FastAPI(title="peyto API", lifespan=lifespan)
    app.state.settings = cfg
    app.state.registry = None

    @app.exception_handler(psycopg.OperationalError)
    async def _db_down(_: Request, exc: psycopg.OperationalError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": "database unavailable"})

    app.include_router(meta.public_router)
    app.include_router(meta.public_router, prefix=API_PREFIX)
    for module in (meta, keys, specs, chains, runs, jobs, forecasts, models):
        app.include_router(module.router, prefix=API_PREFIX)
    return app


def _create_key(args: argparse.Namespace) -> None:
    roles = [r.strip() for r in args.roles.split(",") if r.strip()]
    with connect(args.dsn) as conn:
        row = conn.execute("SELECT core.create_api_key(%s, %s)", (args.principal, roles)).fetchone()
        conn.commit()
    assert row is not None
    print(row[0])


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point of ``peyto-api``: serve with uvicorn, or ``create-key`` to bootstrap a key."""
    parser = argparse.ArgumentParser(prog="peyto-api", description="peyto control-plane API")
    parser.add_argument("--host", default=os.environ.get("PEYTO_API_HOST", DEFAULT_HOST))
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("PEYTO_API_PORT", DEFAULT_PORT))
    )
    sub = parser.add_subparsers(dest="command")
    ck = sub.add_parser("create-key", help="create an API key and print it once")
    ck.add_argument("--principal", required=True)
    ck.add_argument("--roles", required=True, help="comma-separated, e.g. admin")
    ck.add_argument("--dsn", default=os.environ.get("PEYTO_API_DSN"))
    args = parser.parse_args(argv)
    if args.command == "create-key":
        if not args.dsn:
            parser.error("--dsn or PEYTO_API_DSN is required")
        _create_key(args)
        return
    import uvicorn

    try:
        settings = ApiSettings.from_env()
        check_registry_settings(settings)
        app = create_app(settings)
    except ValueError as exc:
        print(f"peyto-api: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    uvicorn.run(app, host=args.host, port=args.port)
