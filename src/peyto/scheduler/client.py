"""A small client of the public API: the only thing the scheduler talks to.

Retries: connection errors and 5xx answers are retried with exponential backoff; a 4xx answer
is a decision of the API (bad request, unknown spec, key without the role) and is never retried.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import httpx

from peyto.scheduler.plan import Schedule

__all__ = ["ApiClient", "ApiError", "ApiRejected", "ApiUnavailable", "ChainCreated"]

log = logging.getLogger(__name__)

DEFAULT_RETRIES = 3
DEFAULT_BACKOFF_SECONDS = 1.0
REQUEST_TIMEOUT_SECONDS = 30.0
SERVER_ERROR = 500
CLIENT_ERROR = 400


class ApiError(Exception):
    """A request to the API did not succeed."""


class ApiRejected(ApiError):
    """The API answered 4xx: retrying the same request cannot help."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


class ApiUnavailable(ApiError):
    """The API did not answer, or answered 5xx, on every attempt."""


@dataclass(frozen=True)
class ChainCreated:
    """Answer of ``POST /v1/chains``; ``created`` is False when it collapsed onto a chain."""

    chain_id: UUID
    origin: datetime
    created: bool


class ApiClient:
    """Authenticated calls to ``/v1`` of the peyto API.

    Args:
        base_url: API root, e.g. ``http://api:8000``.
        api_key: Key of a principal with the ``service`` (or ``admin``) role.
        http: A prepared ``httpx.Client`` (tests pass a ``TestClient``); built from
            ``base_url`` when omitted.
        retries: Attempts per request on connection errors and 5xx.
        backoff_seconds: First wait between attempts; doubles each time.
        sleep: Injected for tests.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        http: httpx.Client | None = None,
        retries: int = DEFAULT_RETRIES,
        backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if retries < 1:
            raise ValueError("retries must be at least 1")
        self._http = http or httpx.Client(base_url=base_url, timeout=REQUEST_TIMEOUT_SECONDS)
        self._headers = {"X-API-Key": api_key}
        self._retries = retries
        self._backoff = backoff_seconds
        self._sleep = sleep

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        wait = self._backoff
        reason = ""
        for attempt in range(1, self._retries + 1):
            try:
                resp = self._http.request(method, path, headers=self._headers, **kwargs)
            except httpx.TransportError as exc:
                reason = f"{type(exc).__name__}: {exc}"
            else:
                if resp.status_code < CLIENT_ERROR:
                    return resp.json() if resp.content else None
                if resp.status_code < SERVER_ERROR:
                    raise ApiRejected(resp.status_code, _detail(resp))
                reason = f"HTTP {resp.status_code}: {_detail(resp)}"
            if attempt < self._retries:
                log.warning(
                    "%s %s failed (%s); retry %d in %.1fs", method, path, reason, attempt, wait
                )
                self._sleep(wait)
                wait *= 2
        raise ApiUnavailable(f"{method} {path} failed after {self._retries} attempts: {reason}")

    def schedules(self) -> list[Schedule]:
        """The run and cron retrain rules of every spec (``GET /v1/schedules``)."""
        body = self._request("GET", "/v1/schedules")
        return [Schedule.from_api(entry) for entry in body]

    def post_chain(
        self,
        spec: str,
        steps: Sequence[str],
        *,
        scheduled_at: datetime | None = None,
        origin: datetime | None = None,
        as_of: str | None = None,
        retrain: Mapping[str, Any] | None = None,
    ) -> ChainCreated:
        """Create (or collapse onto) the chain of one spec and instant (``POST /v1/chains``).

        Exactly one of ``scheduled_at`` (a scheduled instant) or ``origin`` (a backfill).

        Raises:
            ApiRejected: On a 4xx answer.
            ApiUnavailable: If the API stays unreachable or answers 5xx.
        """
        body: dict[str, Any] = {"spec": spec, "steps": list(steps)}
        if scheduled_at is not None:
            body["scheduled_at"] = scheduled_at.isoformat()
        if origin is not None:
            body["origin"] = origin.isoformat()
        if as_of is not None:
            body["as_of"] = as_of
        if retrain is not None:
            body["retrain"] = dict(retrain)
        out = self._request("POST", "/v1/chains", json=body)
        return ChainCreated(
            chain_id=UUID(out["chain_id"]),
            origin=datetime.fromisoformat(out["origin"]),
            created=bool(out["created"]),
        )

    def chain(self, chain_id: UUID | str) -> dict[str, Any]:
        """A chain with its derived status and steps (``GET /v1/chains/{id}``)."""
        out: dict[str, Any] = self._request("GET", f"/v1/chains/{chain_id}")
        return out

    def origins(self, spec: str, start: datetime, end: datetime) -> list[datetime]:
        """Period starts of the spec's grid in ``[start, end)``, following the page cursor."""
        found: list[datetime] = []
        params: dict[str, str] = {"start": start.isoformat(), "end": end.isoformat()}
        while True:
            page = self._request("GET", f"/v1/specs/{spec}/origins", params=params)
            found.extend(datetime.fromisoformat(item) for item in page["items"])
            if page["next_cursor"] is None:
                return found
            params["cursor"] = page["next_cursor"]


def _detail(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:200]
    detail = body.get("detail", body) if isinstance(body, dict) else body
    return str(detail)[:300]
