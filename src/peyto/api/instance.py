"""The ``X-Peyto-Instance`` response header: which replica answered.

Behind the reverse proxy several replicas of one service share a name; the header carries the
container hostname so a client (or the cloud check) can see the load being spread.
"""

from __future__ import annotations

import socket
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response

__all__ = ["INSTANCE_HEADER", "add_instance_header"]

INSTANCE_HEADER = "X-Peyto-Instance"


def add_instance_header(app: FastAPI, instance: str | None = None) -> None:
    """Add ``X-Peyto-Instance`` to every response of ``app``.

    Args:
        app: The application to extend.
        instance: The value to send; the machine's hostname (read once) when omitted.
    """
    value = instance if instance is not None else socket.gethostname()

    @app.middleware("http")
    async def _instance_header(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers[INSTANCE_HEADER] = value
        return response
