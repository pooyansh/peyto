"""The build CLI's client of the model image catalog API."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx

__all__ = ["CatalogClient", "CatalogError", "read_key"]

API_KEY_HEADER = "X-API-Key"
TIMEOUT_SECONDS = 30.0


class CatalogError(RuntimeError):
    """The catalog API refused a request or could not be reached."""


def read_key(path: Path) -> str:
    """The API key stored in ``path`` (surrounding whitespace removed).

    Raises:
        CatalogError: If the file cannot be read or is empty.
    """
    try:
        key = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise CatalogError(f"cannot read the key file {path}: {exc.strerror}") from exc
    if not key:
        raise CatalogError(f"the key file {path} is empty")
    return key


class CatalogClient:
    """``GET`` and ``POST /v1/model-images`` with an API key.

    Args:
        base_url: The API's address, for example ``http://127.0.0.1:8000``.
        key: An API key (admin to record an image).
        transport: Replaces the network (tests).
    """

    def __init__(
        self, base_url: str, key: str, *, transport: httpx.BaseTransport | None = None
    ) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={API_KEY_HEADER: key},
            timeout=TIMEOUT_SECONDS,
            transport=transport,
        )

    def _send(self, method: str, url: str, **kwargs: Any) -> Any:
        try:
            reply = self._client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            raise CatalogError(f"cannot reach the API: {type(exc).__name__}") from exc
        if reply.status_code >= httpx.codes.BAD_REQUEST:
            raise CatalogError(f"{method} {url}: HTTP {reply.status_code}: {reply.text[:500]}")
        return reply.json()

    def list_images(
        self, plugin: str | None = None, *, include_retired: bool = False
    ) -> list[dict[str, Any]]:
        """Images newest first (active ones unless ``include_retired``), optionally of a plugin."""
        params: dict[str, str] = {} if plugin is None else {"plugin": plugin}
        if include_retired:
            params["include_retired"] = "true"
        rows: list[dict[str, Any]] = []
        while True:
            page = self._send("GET", "/v1/model-images", params=params)
            if isinstance(page, list):  # an API from before the catalog was paged
                return [*rows, *page]
            rows += page["items"]
            if page.get("next_cursor") is None:
                return rows
            params = {**params, "cursor": page["next_cursor"]}

    def record(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Record an image; returns the stored row."""
        row: dict[str, Any] = self._send("POST", "/v1/model-images", json=dict(body))
        return row

    def close(self) -> None:
        """Close the connection pool."""
        self._client.close()
