"""Shared loader helpers: cached, checksummed downloads and the observation Parquet writer."""

from __future__ import annotations

import hashlib
import time
import urllib.error
import urllib.request
from datetime import UTC, date, datetime, timedelta
from datetime import time as day_time
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq

from peyto.features.port import OBSERVATION_SCHEMA

__all__ = [
    "CACHE_DIR",
    "DownloadError",
    "download",
    "file_md5",
    "local_midnight_utc",
    "write_observations",
]

CACHE_DIR = Path("showcase/out/cache")
MAX_DOWNLOAD_BYTES = 500 * 1024 * 1024
_ATTEMPTS = 3
_BACKOFF_SECONDS = 2.0
_TIMEOUT_SECONDS = 120
_CHUNK = 1024 * 1024
_EVENT_TIMESTAMP = "event_timestamp"
_OBSERVATION_WITH_KNOWLEDGE = OBSERVATION_SCHEMA.append(
    pa.field(_EVENT_TIMESTAMP, pa.timestamp("us", tz="UTC"))
)


class DownloadError(RuntimeError):
    """A download failed, was too large, or did not match its checksum."""


def file_md5(path: Path) -> str:
    """Hex MD5 of a file (the checksum Zenodo publishes; an integrity check, not security)."""
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def download(
    url: str,
    dest: Path,
    *,
    md5: str | None = None,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
) -> Path:
    """Download ``url`` to ``dest`` unless a verified copy is already there.

    Args:
        url: An https URL.
        dest: Target file; its directory is created.
        md5: Expected hex MD5; a cached file that does not match is fetched again.
        max_bytes: Size cap; a longer response is abandoned.

    Returns:
        ``dest``.

    Raises:
        DownloadError: On a non-https URL, a failure after retries, an oversized body or a
            checksum mismatch.
    """
    if not url.startswith("https://"):
        raise DownloadError(f"only https URLs are fetched, got {url!r}")
    if dest.exists() and (md5 is None or file_md5(dest) == md5):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    last: Exception | None = None
    for attempt in range(_ATTEMPTS):
        try:
            _fetch(url, partial, max_bytes)
            break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            partial.unlink(missing_ok=True)
            if attempt < _ATTEMPTS - 1:
                time.sleep(_BACKOFF_SECONDS * (attempt + 1))
        except BaseException:
            partial.unlink(missing_ok=True)  # e.g. DownloadError for an oversized file
            raise
    else:
        raise DownloadError(f"could not download {url}: {last}") from last
    if md5 is not None and file_md5(partial) != md5:
        partial.unlink(missing_ok=True)
        raise DownloadError(f"checksum mismatch for {url}")
    partial.replace(dest)
    return dest


def _fetch(url: str, partial: Path, max_bytes: int) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "peyto-showcase"})
    with (
        urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response,
        partial.open("wb") as out,
    ):
        size = 0
        while chunk := response.read(_CHUNK):
            size += len(chunk)
            if size > max_bytes:
                raise DownloadError(f"{url} is larger than {max_bytes} bytes")
            out.write(chunk)


def local_midnight_utc(day: date, tz: str) -> datetime:
    """Start of ``day`` in zone ``tz`` as an aware UTC datetime (a daily grid period start)."""
    return datetime.combine(day, day_time.min, tzinfo=ZoneInfo(tz)).astimezone(UTC)


def next_day_midnight_utc(day: date, tz: str) -> datetime:
    """Start of the day after ``day`` in zone ``tz``, in UTC (when ``day``'s value is known)."""
    return local_midnight_utc(day + timedelta(days=1), tz)


def write_observations(table: pa.Table, path: Path) -> int:
    """Validate ``table`` against the observation schema and write it as Parquet.

    Args:
        table: ``series_id``, ``ds``, ``y`` and optionally ``event_timestamp``.
        path: Output file; its directory is created.

    Returns:
        The number of rows written.

    Raises:
        ValueError: If the schema differs from peyto-load's observation schema.
    """
    expected = (
        _OBSERVATION_WITH_KNOWLEDGE
        if _EVENT_TIMESTAMP in table.column_names
        else OBSERVATION_SCHEMA
    )
    if not table.schema.equals(expected):
        raise ValueError(f"observation schema mismatch:\n{table.schema}\nexpected:\n{expected}")
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return table.num_rows
