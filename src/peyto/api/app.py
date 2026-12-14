"""Application factory and ``peyto-api`` entry point."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import sys
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import psycopg
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from peyto.api.body_limit import BodyLimitMiddleware
from peyto.api.deps import connect
from peyto.api.instance import add_instance_header
from peyto.api.keys_admin import bootstrap_key, list_keys, revoke_key, rotate_key
from peyto.api.routes import (
    chains,
    forecasts,
    jobs,
    keys,
    meta,
    model_images,
    models,
    monitoring,
    runs,
    specs,
)
from peyto.api.settings import ApiSettings
from peyto.config.secrets import resolve_or_exit
from peyto.lineage import LineageEmitter, NoopEmitter, emitter_from_env
from peyto.plugins.catalog import PluginCatalog
from peyto.promotion.champion import DbChampionRegistry, postgres_champion_lookup
from peyto.promotion.service import backfill_champions, reconcile_pending
from peyto.registry import ModelRegistry, build_registry, check_registry_settings

__all__ = ["create_app", "main"]

_LOG = logging.getLogger(__name__)
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
API_PREFIX = "/v1"
RECONCILE_INTERVAL_SECONDS = 60.0  # PENDING promotions are closed again this often


def _reconcile(settings: ApiSettings, registry: ModelRegistry) -> None:
    try:
        with connect(settings.dsn) as conn:
            fixed = reconcile_pending(conn, registry)
            conn.commit()
        if fixed:
            _LOG.info("reconcile closed %d pending promotion(s)", len(fixed))
    except (psycopg.Error, OSError) as exc:
        _LOG.error("reconcile skipped: %s", exc)
    except Exception:
        _LOG.exception("reconcile skipped: registry error (see /readyz)")


def backfill_command(dsn: str, registry: ModelRegistry) -> dict[str, int]:
    """Record the registry's current ``@champion`` of every stored spec that has no audit row.

    Run by an operator once after upgrading, never by the running API (see
    :func:`peyto.promotion.service.backfill_champions`).
    """
    with connect(dsn) as conn:
        names = [r[0] for r in conn.execute("SELECT DISTINCT name FROM core.specs ORDER BY name")]
        conn.commit()
        return backfill_champions(conn, registry, names)


def _connector(settings: ApiSettings) -> Callable[[], psycopg.Connection[Any]]:
    return lambda: connect(settings.dsn)


async def _reconcile_forever(settings: ApiSettings, registry: ModelRegistry) -> None:
    """Close PENDING promotions (a crash between the alias move and DONE) while the API runs."""
    while True:
        await asyncio.sleep(RECONCILE_INTERVAL_SECONDS)
        await asyncio.to_thread(_reconcile, settings, registry)


def _build_lineage() -> LineageEmitter:
    try:
        return emitter_from_env()
    except ImportError:
        _LOG.exception("lineage is configured but the 'lineage' extra is missing: lineage is off")
        return NoopEmitter()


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
        # The champion is the promotion audit's, not the registry alias (anyone who can reach
        # MLflow can move the alias).
        reg = (
            registry
            if registry is not None
            else DbChampionRegistry(build_registry(cfg), postgres_champion_lookup(_connector(cfg)))
        )
        app.state.registry = reg
        app.state.lineage = _build_lineage()
        reconciler: asyncio.Task[None] | None = None
        if cfg.reconcile_on_startup:
            _reconcile(cfg, reg)
            reconciler = asyncio.create_task(_reconcile_forever(cfg, reg))
        try:
            yield
        finally:
            if reconciler is not None:
                reconciler.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reconciler
            app.state.lineage.close()
            close = getattr(reg, "close", None)
            if registry is None and callable(close):
                close()

    docs = {} if cfg.docs else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(title="peyto API", lifespan=lifespan, **docs)  # type: ignore[arg-type]
    # Added first, so it sits inside the instance header: a 413 names the replica too.
    app.add_middleware(BodyLimitMiddleware, max_bytes=cfg.max_body_bytes)
    add_instance_header(app)
    app.state.settings = cfg
    app.state.registry = None
    app.state.lineage = NoopEmitter()
    app.state.catalog = PluginCatalog(lambda: connect(cfg.dsn))

    @app.exception_handler(psycopg.OperationalError)
    async def _db_down(_: Request, exc: psycopg.OperationalError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": "database unavailable"})

    app.include_router(meta.public_router)
    app.include_router(meta.public_router, prefix=API_PREFIX)
    for module in (
        meta,
        keys,
        specs,
        chains,
        runs,
        jobs,
        forecasts,
        models,
        model_images,
        monitoring,
    ):
        app.include_router(module.router, prefix=API_PREFIX)
    return app


def _split_roles(text: str) -> list[str]:
    return [r.strip() for r in text.split(",") if r.strip()]


def _create_key(args: argparse.Namespace) -> None:
    roles = _split_roles(args.roles)
    if not roles:
        print("peyto-api: --roles must not be empty", file=sys.stderr)
        raise SystemExit(2)
    with connect(args.dsn) as conn:
        row = conn.execute(
            "SELECT core.create_api_key(%s, %s, NULL)", (args.principal, roles)
        ).fetchone()
        conn.commit()
    assert row is not None
    print(row[0])


def _parse_at(text: str) -> datetime:
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        print(f"peyto-api: --at: invalid time {text!r}", file=sys.stderr)
        raise SystemExit(2) from None


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point of ``peyto-api``: serve with uvicorn, or run an operator subcommand."""
    resolve_or_exit()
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
    bk = sub.add_parser("bootstrap-key", help="register $PEYTO_BOOTSTRAP_KEY as an API key")
    bk.add_argument("--principal", default=os.environ.get("PEYTO_BOOTSTRAP_PRINCIPAL", "admin"))
    bk.add_argument("--roles", default="admin", help="comma-separated")
    bk.add_argument(
        "--dsn",
        default=os.environ.get("PEYTO_BOOTSTRAP_DSN") or os.environ.get("PEYTO_MIGRATE_APP_DSN"),
        help="a superuser DSN ($PEYTO_BOOTSTRAP_DSN or $PEYTO_MIGRATE_APP_DSN)",
    )
    rk = sub.add_parser("rotate-key", help="issue a new key; the old ones expire after a grace")
    rk.add_argument("--principal", required=True)
    rk.add_argument("--grace", required=True, help="how long the old keys keep working, e.g. 24h")
    rk.add_argument("--expires-in", help="lifetime of the new key (default: as the newest key)")
    rk.add_argument("--roles", help="comma-separated roles of the new key (default: as the old)")
    rk.add_argument("--dsn", default=os.environ.get("PEYTO_API_DSN"))
    bk.add_argument(
        "--grace",
        help="how long the bootstrap key it replaces keeps working "
        "(default: $PEYTO_BOOTSTRAP_GRACE or 24h)",
    )
    rv = sub.add_parser("revoke-key", help="revoke a key by id (sha256 hex prefix), audited")
    rv.add_argument("key_id", help="hex sha256 of the key or a prefix of 8+ digits (list-keys)")
    when = rv.add_mutually_exclusive_group()
    when.add_argument("--grace", help="end the key after this long, e.g. 24h (default: now)")
    when.add_argument("--at", help="end the key at this ISO time with zone, e.g. 2026-12-20T00:00Z")
    rv.add_argument("--force", action="store_true", help="allow revoking the last active admin key")
    rv.add_argument("--dsn", default=os.environ.get("PEYTO_API_DSN"))
    lk = sub.add_parser("list-keys", help="list stored keys by id prefix (never the key itself)")
    lk.add_argument("--principal")
    lk.add_argument("--dsn", default=os.environ.get("PEYTO_API_DSN"))
    bf = sub.add_parser(
        "backfill-champions",
        help="one-off, after upgrading: record each spec's current registry @champion in the audit",
    )
    bf.add_argument("--dsn", default=os.environ.get("PEYTO_API_DSN"))
    args = parser.parse_args(argv)
    if args.command == "backfill-champions":
        if not args.dsn:
            parser.error("--dsn or PEYTO_API_DSN is required")
        try:
            settings = ApiSettings.from_env()
            recorded = backfill_command(args.dsn, build_registry(settings))
        except ValueError as exc:
            print(f"peyto-api: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
        for name, version in recorded.items():
            print(f"peyto-api: recorded {name} champion v{version} (actor backfill)")
        print(f"peyto-api: {len(recorded)} champion(s) recorded; specs with an audit row skipped")
        return
    if args.command == "revoke-key":
        if not args.dsn:
            parser.error("--dsn or PEYTO_API_DSN is required")
        at = _parse_at(args.at) if args.at else None
        ended = revoke_key(args.dsn, args.key_id.lower(), args.grace, at, args.force)
        print(f"peyto-api: key {args.key_id.lower()} ends at {ended.isoformat()}")
        return
    if args.command == "list-keys":
        if not args.dsn:
            parser.error("--dsn or PEYTO_API_DSN is required")
        for info in list_keys(args.dsn, args.principal):
            ends = info.revoked_at or info.expires_at
            print(
                f"{info.key_id}  {info.state:<8}  {info.principal}  {','.join(info.roles)}"
                f"  ends={ends.isoformat() if ends else '-'}"
                f"{'  bootstrap' if info.bootstrap else ''}"
            )
        return
    if args.command == "rotate-key":
        if not args.dsn:
            parser.error("--dsn or PEYTO_API_DSN is required")
        new_roles = None if args.roles is None else _split_roles(args.roles)
        print(rotate_key(args.dsn, args.principal, args.grace, args.expires_in, new_roles))
        return
    if args.command == "bootstrap-key":
        if not args.dsn:
            parser.error("--dsn or PEYTO_BOOTSTRAP_DSN is required")
        roles = _split_roles(args.roles)
        created = bootstrap_key(args.dsn, args.principal, roles, args.grace)
        print(f"peyto-api: bootstrap key {'registered' if created else 'already registered'}")
        return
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
