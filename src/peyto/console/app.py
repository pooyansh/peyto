"""FastAPI app for the read-only console: server-rendered pages over :mod:`peyto.console.queries`.

The database is optional per request: with no DSN, or when Postgres is unreachable, pages render
a banner instead of failing; ``/time`` never needs a database.
"""

from __future__ import annotations

import argparse
import functools
import logging
import os
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, TypeVar
from urllib.parse import quote
from uuid import UUID
from zoneinfo import ZoneInfo

import anyio
import anyio.to_thread
import psycopg
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from jinja2 import Environment, PackageLoader, select_autoescape
from psycopg.conninfo import conninfo_to_dict

from peyto.config.secrets import resolve_or_exit
from peyto.console import queries
from peyto.console.alb import (
    ACCESS_TOKEN_HEADER,
    ALB_ARN_ENV,
    ALB_REGION_ENV,
    DEFAULT_GROUPS_CLAIM,
    GROUPS_CLAIM_ENV,
    AlbVerifier,
    cognito_verifier_from_env,
)
from peyto.console.alb import (
    HEADER as ALB_HEADER,
)
from peyto.console.auth import (
    AUTH_ENV,
    PROXY_SECRET_ENV,
    AuthMode,
    AuthRejectedError,
    RoleGroups,
    auth_mode_from_env,
    check_proxy_secret,
    default_role_from_env,
    principal_from_headers,
)
from peyto.console.timepreview import preview
from peyto.timegrid import GridError, parse_duration, validate_tz

__all__ = ["connection_kwargs", "create_app", "main"]

DSN_ENV = "PEYTO_CONSOLE_DSN"
_LOG = logging.getLogger(__name__)
# The pages are server-rendered with one inline <style> block and no script, image or font.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; "
        "frame-ancestors 'none'; base-uri 'none'"
    ),
}
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8002
HEALTHZ_PATH = "/healthz"
ALB_MAX_THREADS = 4  # concurrent token verifications, so key fetches cannot exhaust threads
REFRESH_SECONDS = 5
CONNECT_TIMEOUT_S = 3
STATEMENT_TIMEOUT_MS = 5000
MAX_RUN_TIMES_SHOWN = 200
MAX_HORIZON = 200
MAX_WINDOW = timedelta(days=31)
MAX_LAG = timedelta(days=366)
MIN_AT_YEAR = 1900
MAX_AT_YEAR = 2200
DEFAULT_CALENDAR_PAST_DAYS = 30
DEFAULT_CALENDAR_FUTURE_DAYS = 60
MAX_CHAIN_RUNS = 200
T = TypeVar("T")


def _utc(value: datetime | None) -> datetime | None:
    return None if value is None else value.astimezone(UTC)


def _ts(value: datetime | None) -> str:
    v = _utc(value)
    return "-" if v is None else v.strftime("%Y-%m-%d %H:%M:%S") + "Z"


def _span(seconds: float) -> str:
    s = int(abs(seconds))
    for unit, size in (("d", 86400), ("h", 3600), ("min", 60)):
        if s >= size:
            return f"{s // size} {unit}"
    return f"{s} s"


def _ago(value: datetime | None) -> str:
    """Relative time such as ``12 s ago`` (or ``in 5 min`` for future instants)."""
    if value is None:
        return "-"
    delta = (datetime.now(UTC) - value).total_seconds()
    return f"{_span(delta)} ago" if delta >= 0 else f"in {_span(delta)}"


def _age(seconds: float | None) -> str:
    return "-" if seconds is None else _span(seconds)


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    return f"{seconds:.1f} s" if seconds < 60 else _span(seconds)


def _origin_path(spec: str, origin: datetime) -> str:
    stamp = origin.astimezone(UTC).isoformat()
    return f"/publishing/{quote(spec, safe='')}/{quote(stamp, safe='')}"


def _environment() -> Environment:
    env = Environment(
        loader=PackageLoader("peyto.console", "templates"),
        autoescape=select_autoescape(["html"], default=True),
    )
    env.filters.update(ts=_ts, ago=_ago, age=_age, dur=_duration)
    env.globals["origin_path"] = _origin_path
    env.globals["STATES"] = queries.STATES
    return env


def connection_kwargs(dsn: str) -> dict[str, Any]:
    """Parse ``dsn`` and add read-only/timeout options to any ``options`` it already has."""
    params: dict[str, Any] = conninfo_to_dict(dsn)
    ours = f"-c default_transaction_read_only=on -c statement_timeout={STATEMENT_TIMEOUT_MS}"
    existing = str(params.get("options") or "").strip()
    params["options"] = f"{existing} {ours}" if existing else ours
    return params


@dataclass(frozen=True)
class _Db:
    dsn: str | None

    def run(self, fn: Callable[[psycopg.Connection[Any]], T]) -> T:
        """Run ``fn`` on a short-lived read-only connection."""
        if not self.dsn:
            raise _NoDatabaseError("no database configured: set PEYTO_CONSOLE_DSN or pass --dsn")
        params = connection_kwargs(self.dsn)
        params.setdefault("connect_timeout", CONNECT_TIMEOUT_S)
        with psycopg.connect(autocommit=True, **params) as conn:
            return fn(conn)


class _NotFoundError(Exception):
    """A requested record does not exist."""


class _NoDatabaseError(Exception):
    """The console was started without a DSN."""


def _banner_for(exc: Exception) -> str:
    if isinstance(exc, _NoDatabaseError):
        return str(exc)
    if isinstance(exc, psycopg.OperationalError):
        return (
            "database unreachable: " + (str(exc).strip().splitlines() or ["connection failed"])[0]
        )
    return f"database error: {type(exc).__name__}"


def _bool_param(request: Request, name: str, default: bool = True) -> bool:
    raw = request.query_params.get(name)
    return default if raw is None else raw.lower() not in {"0", "false", "off", "no"}


def _int_param(request: Request, name: str, default: int, upper: int = queries.MAX_LIMIT) -> int:
    try:
        return max(1, min(int(request.query_params.get(name, default)), upper))
    except ValueError:
        return default


def _parse_origin(text: str) -> datetime | None:
    try:
        value = datetime.fromisoformat(text)
    except ValueError:
        return None
    return value if value.tzinfo is not None else None


def create_app(
    dsn: str | None = None,
    *,
    auth_mode: AuthMode | None = None,
    role_groups: RoleGroups | None = None,
    proxy_secret: str | None = None,
    alb_verifier: AlbVerifier | None = None,
) -> FastAPI:
    """Build the console app.

    Args:
        dsn: Postgres DSN; falls back to ``PEYTO_CONSOLE_DSN``; None means no database.
        auth_mode: ``proxy`` trusts the oauth2-proxy headers and requires a role; ``none``
            ignores them. Falls back to ``PEYTO_CONSOLE_AUTH``, which has no default.
        role_groups: Group names that grant each role; falls back to the
            ``PEYTO_CONSOLE_*_GROUPS`` variables.
        proxy_secret: The secret the proxy sends in ``X-Peyto-Proxy-Secret``; required in proxy
            mode, where a request without it is refused (403) before any identity header is
            read. Falls back to ``PEYTO_CONSOLE_PROXY_TOKEN`` (or ``..._FILE``).
        alb_verifier: Verifier of the ALB-signed identity header, used in ``alb`` mode. Built
            from ``PEYTO_CONSOLE_ALB_ARN`` and ``PEYTO_CONSOLE_ALB_REGION`` when not given.

    Raises:
        ValueError: If ``PEYTO_CONSOLE_AUTH`` is unset (and ``auth_mode`` not given), the auth
            environment variables hold invalid values, proxy mode has
            no proxy secret, or alb mode has no load balancer ARN and region.
    """
    app = FastAPI(title="peyto console", docs_url=None, redoc_url=None, openapi_url=None)
    db = _Db(dsn if dsn is not None else os.environ.get(DSN_ENV))
    env = _environment()
    mode = auth_mode if auth_mode is not None else auth_mode_from_env(os.environ)
    groups_map = role_groups if role_groups is not None else RoleGroups.from_env(os.environ)
    secret = (proxy_secret if proxy_secret is not None else os.environ.get(PROXY_SECRET_ENV)) or ""
    if mode is AuthMode.NONE:
        _LOG.warning(
            "%s=none: the console shows every page to anyone who can reach it; "
            "use it for local development only",
            AUTH_ENV,
        )
    if mode is AuthMode.PROXY and not secret:
        raise ValueError(
            f"{PROXY_SECRET_ENV} (or {PROXY_SECRET_ENV}_FILE) is required in proxy mode"
        )

    if alb_verifier is not None and mode is not AuthMode.ALB:
        raise ValueError("alb_verifier is only valid in alb mode")
    default_role = default_role_from_env(os.environ) if mode is AuthMode.ALB else None
    alb_limiter: list[anyio.CapacityLimiter] = []  # made on first use, inside the event loop
    groups_claim = os.environ.get(GROUPS_CLAIM_ENV, "").strip() or DEFAULT_GROUPS_CLAIM
    verifier = alb_verifier
    if mode is AuthMode.ALB and verifier is None:
        arn, region = os.environ.get(ALB_ARN_ENV, ""), os.environ.get(ALB_REGION_ENV, "")
        if not arn or not region:
            raise ValueError(f"{ALB_ARN_ENV} and {ALB_REGION_ENV} are required in alb mode")
        verifier = AlbVerifier(
            alb_arn=arn, region=region, access=cognito_verifier_from_env(os.environ)
        )

    async def sign_in(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request.state.principal = None
        if request.url.path == HEALTHZ_PATH:
            return await call_next(request)
        try:
            if mode is AuthMode.ALB and verifier is not None:  # only the ALB-signed header counts
                token = request.headers.get(ALB_HEADER, "")
                if not token:
                    raise AuthRejectedError(401, "sign-in required")
                if not alb_limiter:
                    alb_limiter.append(anyio.CapacityLimiter(ALB_MAX_THREADS))
                # Key and JWKS fetches block, so verification runs in a worker thread.
                request.state.principal = await anyio.to_thread.run_sync(
                    functools.partial(
                        verifier.principal,
                        token,
                        groups_map,
                        groups_claim,
                        default_role,
                        access_token=request.headers.get(ACCESS_TOKEN_HEADER),
                    ),
                    limiter=alb_limiter[0],
                )
            else:
                check_proxy_secret(request.headers, secret)  # before any identity header is read
                request.state.principal = principal_from_headers(request.headers, groups_map)
        except AuthRejectedError as exc:
            page = env.get_template("message.html").render(
                request_path=request.url.path, live=False, refresh=0, principal=None,
                message=str(exc),
            )  # fmt: skip
            return HTMLResponse(page, status_code=exc.status_code)
        return await call_next(request)

    if mode is not AuthMode.NONE:  # in the default mode the headers are never read
        app.middleware("http")(sign_in)

    @app.middleware("http")  # added last, so it wraps sign-in: refusals carry the headers too
    async def security_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    def render(
        request: Request,
        template: str,
        *,
        live: bool = False,
        status_code: int = 200,
        **ctx: Any,
    ) -> HTMLResponse:
        refresh = REFRESH_SECONDS if live and _bool_param(request, "refresh") else 0
        html = env.get_template(template).render(
            request_path=request.url.path,
            principal=getattr(request.state, "principal", None),
            live=live,
            refresh=refresh,
            refresh_url=str(request.url.include_query_params(refresh=int(not refresh))),
            now=datetime.now(UTC),
            **ctx,
        )
        return HTMLResponse(html, status_code=status_code)

    def db_page(
        request: Request,
        template: str,
        load: Callable[[psycopg.Connection[Any]], dict[str, Any]],
        *,
        empty: dict[str, Any],
        **common: Any,
    ) -> HTMLResponse:
        try:
            ctx = db.run(load)
            banner = None
        except _NotFoundError as exc:
            return render(request, "message.html", message=str(exc), status_code=404)
        except (_NoDatabaseError, psycopg.Error) as exc:
            ctx, banner = empty, _banner_for(exc)
        return render(
            request, template, live=True, banner=banner, has_dsn=bool(db.dsn), **common, **ctx
        )

    @app.get(HEALTHZ_PATH)
    def healthz() -> JSONResponse:
        if not db.dsn:
            return JSONResponse({"status": "ok", "database": "unconfigured"})
        try:
            db.run(lambda c: c.execute("SELECT 1").fetchone())
        except psycopg.Error:
            return JSONResponse({"status": "degraded", "database": "down"}, status_code=503)
        return JSONResponse({"status": "ok", "database": "up"})

    @app.get("/", response_class=HTMLResponse)
    def overview(request: Request) -> HTMLResponse:
        def load(conn: psycopg.Connection[Any]) -> dict[str, Any]:
            return {
                "summary": queries.queue_summary(conn),
                "leases": queries.active_leases(conn),
                "chains": queries.recent_chains(conn, limit=10),
            }

        return db_page(
            request, "overview.html", load, empty={"summary": None, "leases": (), "chains": ()}
        )

    @app.get("/chains", response_class=HTMLResponse)
    def chains(request: Request) -> HTMLResponse:
        spec = request.query_params.get("spec") or None
        limit = _int_param(request, "limit", 50)

        def load(conn: psycopg.Connection[Any]) -> dict[str, Any]:
            return {"chains": queries.recent_chains(conn, limit=limit, spec=spec)}

        return db_page(request, "chains.html", load, empty={"chains": ()}, spec=spec)

    @app.get("/chains/{chain_id}", response_class=HTMLResponse)
    def chain_detail(request: Request, chain_id: str) -> HTMLResponse:
        try:
            parsed = UUID(chain_id)
        except ValueError:
            return render(request, "message.html", message="not a chain id", status_code=404)

        def load(conn: psycopg.Connection[Any]) -> dict[str, Any]:
            found = queries.chain(conn, parsed)
            if found is None:
                raise _NotFoundError("chain not found")
            job_ids = list(dict.fromkeys(j.id for j in found.jobs))
            attempts = queries.runs_for_jobs(conn, job_ids, MAX_CHAIN_RUNS)
            return {"chain": found, "runs": attempts}

        return db_page(request, "chain.html", load, empty={"chain": None, "runs": ()})

    @app.get("/runs", response_class=HTMLResponse)
    def runs(request: Request) -> HTMLResponse:
        limit = _int_param(request, "limit", 100)
        job = request.query_params.get("job")
        job_id: UUID | None = None
        if job:
            try:
                job_id = UUID(job)
            except ValueError:
                return render(request, "message.html", message="not a job id", status_code=404)

        def load(conn: psycopg.Connection[Any]) -> dict[str, Any]:
            return {"runs": queries.recent_runs(conn, limit=limit, job_id=job_id)}

        return db_page(request, "runs.html", load, empty={"runs": ()}, job=job)

    @app.get("/publishing", response_class=HTMLResponse)
    def publishing(request: Request) -> HTMLResponse:
        spec = request.query_params.get("spec") or None
        limit = _int_param(request, "limit", 100)

        def load(conn: psycopg.Connection[Any]) -> dict[str, Any]:
            return {"pubs": queries.publications(conn, limit=limit, spec=spec)}

        return db_page(request, "publishing.html", load, empty={"pubs": ()}, spec=spec)

    @app.get("/publishing/{spec}/{origin}", response_class=HTMLResponse)
    def publishing_preview(request: Request, spec: str, origin: str) -> HTMLResponse:
        when = _parse_origin(origin)
        if when is None:
            return render(request, "message.html", message="invalid origin", status_code=404)
        limit = _int_param(request, "limit", 50)

        def load(conn: psycopg.Connection[Any]) -> dict[str, Any]:
            rows = queries.forecast_preview(conn, spec, when, limit=limit)
            return {"pub": queries.publication(conn, spec, when), "rows": rows}

        return db_page(
            request, "forecast.html", load, empty={"pub": None, "rows": ()}, spec=spec, origin=when
        )

    @app.get("/models", response_class=HTMLResponse)
    def models(request: Request) -> HTMLResponse:
        model = request.query_params.get("model") or None
        limit = _int_param(request, "limit", 100)

        def load(conn: psycopg.Connection[Any]) -> dict[str, Any]:
            champs = queries.champions(conn)
            if model:
                champs = tuple(c for c in champs if c.model_name == model)
            return {
                "champions": champs,
                "promotions": queries.promotions(conn, model=model, limit=limit),
            }

        return db_page(
            request, "models.html", load, empty={"champions": (), "promotions": ()}, model=model
        )

    @app.get("/accuracy", response_class=HTMLResponse)
    def accuracy_page(request: Request) -> HTMLResponse:
        spec = request.query_params.get("spec") or None
        limit = _int_param(request, "limit", 50)

        def load(conn: psycopg.Connection[Any]) -> dict[str, Any]:
            ctx: dict[str, Any] = {
                "specs": queries.accuracy_specs(conn),
                "by_h": (),
                "by_origin": (),
            }
            if spec:
                ctx["by_h"] = queries.accuracy(conn, spec, "h")
                ctx["by_origin"] = queries.accuracy(conn, spec, "origin", limit)
            return ctx

        return db_page(
            request,
            "accuracy.html",
            load,
            empty={"specs": (), "by_h": (), "by_origin": ()},
            spec=spec,
        )

    @app.get("/time", response_class=HTMLResponse)
    def time_page(request: Request) -> HTMLResponse:
        return render(request, "time.html", **_time_context(request.query_params))

    return app


_DEFAULT_FORM: dict[str, str] = {
    "kind": "fixed",
    "every": "10m",
    "tz": "UTC",
    "lag": "2m",
    "at": "",
    "horizon": "3",
    "gap": "0",
    "window": "1h",
    "first": "",
    "last": "",
    "holidays": "",
}


def _form_values(params: Mapping[str, str]) -> dict[str, str]:
    values = {k: params.get(k, d).strip() for k, d in _DEFAULT_FORM.items()}
    today = datetime.now(UTC).date()
    past, future = DEFAULT_CALENDAR_PAST_DAYS, DEFAULT_CALENDAR_FUTURE_DAYS
    values["first"] = values["first"] or (today - timedelta(days=past)).isoformat()
    values["last"] = values["last"] or (today + timedelta(days=future)).isoformat()
    return values


def _parse_at(text: str, tz: str) -> datetime:
    if not text:
        return datetime.now(UTC)
    try:
        value = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"invalid 'at' {text!r}; expected YYYY-MM-DDTHH:MM") from exc
    if not MIN_AT_YEAR <= value.year <= MAX_AT_YEAR:
        raise ValueError(f"'at' year must be between {MIN_AT_YEAR} and {MAX_AT_YEAR}")
    return value if value.tzinfo else value.replace(tzinfo=validate_tz(tz))


def _split(text: str) -> list[str]:
    return [p for p in text.replace(",", " ").split() if p]


def _bounded_int(text: str, name: str, low: int, high: int) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def _time_context(params: Mapping[str, str]) -> dict[str, Any]:
    form = _form_values(params)
    ctx: dict[str, Any] = {"form": form, "result": None, "error": None, "tz": None, "banner": None}
    try:
        tz = form["tz"]
        zone: ZoneInfo = validate_tz(tz)
        cfg: dict[str, Any] = {"kind": form["kind"]}
        if form["kind"] == "fixed":
            cfg["every"] = form["every"]
        elif form["kind"] == "calendar":
            cfg.update(
                first=date.fromisoformat(form["first"]),
                last=date.fromisoformat(form["last"]),
                holidays=[date.fromisoformat(h) for h in _split(form["holidays"])],
            )
        window = parse_duration(form["window"])
        if window > MAX_WINDOW:
            raise ValueError("window must be at most 31d")
        if parse_duration(form["lag"]) > MAX_LAG:
            raise ValueError("lag must be at most 366d")
        result = preview(
            cfg,
            tz,
            form["lag"],
            _parse_at(form["at"], tz),
            _bounded_int(form["horizon"], "horizon", 1, MAX_HORIZON),
            _bounded_int(form["gap"], "gap", 0, MAX_HORIZON),
            window,
        )
        ctx.update(result=result, tz=zone, shown_runs=result.run_times[:MAX_RUN_TIMES_SHOWN])
    except (ValueError, OverflowError, GridError) as exc:
        ctx["error"] = str(exc)
    return ctx


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point of ``peyto-console``: serve the console with uvicorn."""
    resolve_or_exit()
    import uvicorn

    parser = argparse.ArgumentParser(prog="peyto-console", description="Read-only peyto console")
    parser.add_argument("--dsn", default=os.environ.get(DSN_ENV), help=f"Postgres DSN (${DSN_ENV})")
    parser.add_argument("--host", default=os.environ.get("PEYTO_CONSOLE_HOST", DEFAULT_HOST))
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("PEYTO_CONSOLE_PORT", DEFAULT_PORT))
    )
    args = parser.parse_args(argv)
    try:
        app = create_app(args.dsn or None)
    except ValueError as exc:
        print(f"peyto-console: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    uvicorn.run(app, host=args.host, port=args.port)
