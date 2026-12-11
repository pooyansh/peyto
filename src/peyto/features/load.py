"""``peyto-load``: load observations from a Parquet or CSV file as ``feature_loader``.

A thin wrapper over :func:`peyto.features.postgres.load_observations` and
:func:`peyto.features.postgres.load_feast_observations`. The file has the columns ``series_id``,
``ds`` (period start) and ``y``, and optionally ``event_timestamp``: when the value became known.
Rows without one get ``--loaded-at``. A correction is a new row with a later knowledge time.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.fs as pafs
import pyarrow.parquet as pq

from peyto.config.secrets import resolve_or_exit
from peyto.features.port import OBSERVATION_SCHEMA
from peyto.features.postgres import load_feast_observations, load_observations

__all__ = ["DSN_ENV", "ObservationFileError", "load_file", "main", "read_observation_file"]

DSN_ENV = "PEYTO_FEATURES_LOADER_DSN"
SOURCE_ENV = "PEYTO_FEATURE_SOURCE"
KNOWLEDGE_COLUMN = "event_timestamp"
REQUIRED_COLUMNS = ("series_id", "ds", "y")
TARGETS = ("postgres", "feast")
EXIT_BAD_INPUT = 2
EXIT_DB_ERROR = 1
_TS_TYPE = pa.timestamp("us", tz="UTC")


class ObservationFileError(ValueError):
    """The observation file cannot be loaded; the message says why."""


URI_MARK = "://"


def _is_uri(source: str | Path) -> bool:
    return isinstance(source, str) and URI_MARK in source


def _redacted(source: str | Path) -> tuple[str, str]:
    """``source`` for messages, without ``user:pass@``, and the userinfo that was removed."""
    text = str(source)
    if not _is_uri(source):
        return text, ""
    parts = urlsplit(text)
    userinfo, at, host = parts.netloc.rpartition("@")
    if not at:
        return text, ""
    return urlunsplit(parts._replace(netloc=host)), userinfo


def _read_table(source: str | Path) -> pa.Table:
    """Read a ``.parquet`` or ``.csv`` file from a local path or a URI such as ``s3://b/k``.

    A URI goes through pyarrow's filesystems; on ECS the S3 one takes the task role's
    credentials and ``AWS_DEFAULT_REGION`` from the environment.
    """
    name = urlsplit(str(source)).path if _is_uri(source) else str(source)
    suffix = Path(name).suffix.lower()
    shown, userinfo = _redacted(source)
    if suffix not in (".parquet", ".csv"):
        raise ObservationFileError(f"{shown}: expected a .parquet or .csv file")
    try:
        if _is_uri(source):
            filesystem, path = pafs.FileSystem.from_uri(str(source))
        else:
            filesystem, path = None, str(source)
        if suffix == ".parquet":
            return pq.read_table(path, filesystem=filesystem)
        if filesystem is None:
            return pacsv.read_csv(path)
        with filesystem.open_input_file(path) as handle:
            return pacsv.read_csv(cast(Any, handle))  # NativeFile is file-like
    except (OSError, pa.ArrowException) as exc:
        reason = str(exc).replace(str(source), shown)
        if userinfo:
            reason = reason.replace(userinfo, "***")
        raise ObservationFileError(f"cannot read {shown}: {reason}") from None


def _timestamps(table: pa.Table, name: str) -> pa.ChunkedArray[Any]:
    """Column ``name`` as timestamp[us, UTC] (naive values are taken as UTC)."""
    column = table.column(name)
    try:
        if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
            column = pc.cast(column, pa.timestamp("us", tz="UTC"))
        return column.cast(_TS_TYPE)
    except pa.ArrowException as exc:
        raise ObservationFileError(f"column {name} is not a timestamp: {exc}") from exc


def _normalise(table: pa.Table) -> pa.Table:
    missing = [c for c in REQUIRED_COLUMNS if c not in table.column_names]
    if missing:
        raise ObservationFileError(f"missing column(s): {', '.join(missing)}")
    columns: dict[str, Any] = {
        "series_id": table.column("series_id").cast(pa.string()),
        "ds": _timestamps(table, "ds"),
    }
    try:
        columns["y"] = table.column("y").cast(pa.float64())
    except pa.ArrowException as exc:
        raise ObservationFileError(f"column y is not numeric: {exc}") from exc
    if KNOWLEDGE_COLUMN in table.column_names:
        columns[KNOWLEDGE_COLUMN] = _timestamps(table, KNOWLEDGE_COLUMN)
    out = pa.table(columns)
    for name in out.column_names:
        if name != KNOWLEDGE_COLUMN and out.column(name).null_count:
            raise ObservationFileError(f"column {name} has empty values")
    return out


def read_observation_file(path: str | Path, loaded_at: datetime) -> list[tuple[datetime, pa.Table]]:
    """Read and validate a file; the rows grouped by knowledge time.

    Args:
        path: A ``.parquet`` or ``.csv`` file, as a local path or a URI such as
            ``s3://bucket/ingest/obs.parquet``, with ``series_id``, ``ds``, ``y`` and optionally
            ``event_timestamp``.
        loaded_at: The knowledge time of rows that have no ``event_timestamp``.

    Returns:
        ``(knowledge_time, observations)`` pairs; each table has the observation schema.

    Raises:
        ObservationFileError: The file is unreadable, a column is missing or malformed, or a
            series has two values for one period and knowledge time.
    """
    table = _normalise(_read_table(path))
    if KNOWLEDGE_COLUMN in table.column_names:
        known = table.column(KNOWLEDGE_COLUMN)
        known = pc.if_else(pc.is_null(known), pa.scalar(loaded_at, _TS_TYPE), known)
    else:
        known = pa.chunked_array([pa.array([loaded_at] * table.num_rows, _TS_TYPE)])
    keyed = table.select(list(REQUIRED_COLUMNS)).append_column("known", known)
    duplicates = keyed.group_by(["series_id", "ds", "known"]).aggregate([([], "count_all")])
    if (pc.max(duplicates.column("count_all")).as_py() or 0) > 1:
        raise ObservationFileError("a series has two values for one ds and event_timestamp")
    batches: list[tuple[datetime, pa.Table]] = []
    for stamp in sorted({t for t in known.to_pylist() if t is not None}):
        part = keyed.filter(pc.equal(keyed.column("known"), pa.scalar(stamp, _TS_TYPE)))
        batches.append((stamp, part.select(list(REQUIRED_COLUMNS)).cast(OBSERVATION_SCHEMA)))
    return batches


def load_file(
    conn: psycopg.Connection[Any],
    path: str | Path,
    dataset: str,
    loaded_at: datetime,
    *,
    target: str = "postgres",
) -> int:
    """Insert every row of ``path`` through the existing loader of ``target``.

    Args:
        conn: Connection with INSERT rights (``feature_loader``); the caller commits.
        path: The observation file: a local path or a URI (see :func:`read_observation_file`).
        dataset: Dataset name for the ``postgres`` target (the Feast target has one table).
        loaded_at: Knowledge time of rows without ``event_timestamp``.
        target: ``postgres`` (``features.observations``) or ``feast`` (``features.target_values``).

    Returns:
        Number of rows inserted.

    Raises:
        ObservationFileError: See :func:`read_observation_file`.
    """
    inserted = 0
    for stamp, table in read_observation_file(path, loaded_at):
        if target == "feast":
            inserted += load_feast_observations(conn, table, stamp)
        else:
            inserted += load_observations(conn, dataset, table, loaded_at=stamp)
    return inserted


def _parse_time(text: str) -> datetime:
    try:
        value = datetime.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an ISO-8601 timestamp: {text!r}") from None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="peyto-load", description=f"Load observations as feature_loader ({DSN_ENV})."
    )
    parser.add_argument("--dataset", required=True, help="dataset name (postgres target)")
    parser.add_argument(
        "--file",
        required=True,
        type=str,
        help="a .parquet or .csv path, or a URI such as s3://bucket/ingest/obs.parquet",
    )
    parser.add_argument(
        "--loaded-at",
        required=True,
        type=_parse_time,
        help="when the values became known (ISO-8601; naive means UTC); "
        f"used for rows without {KNOWLEDGE_COLUMN}",
    )
    parser.add_argument(
        "--target",
        choices=TARGETS,
        default=None,
        help=f"default: ${SOURCE_ENV}, else postgres",
    )
    return parser


def _first_line(exc: Exception) -> str:
    """The first line of the error text; psycopg does not put the DSN password in it."""
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


def main(
    argv: Sequence[str] | None = None,
    connect: Callable[[str], psycopg.Connection[Any]] = psycopg.connect,
) -> int:
    """Run ``peyto-load``; returns an exit code (2 for bad input or configuration)."""
    resolve_or_exit()
    args = _parser().parse_args(argv)
    target = args.target or os.environ.get(SOURCE_ENV) or "postgres"
    if target not in TARGETS:
        print(f"peyto-load: {SOURCE_ENV} must be one of {TARGETS}, got {target!r}", file=sys.stderr)
        return EXIT_BAD_INPUT
    dsn = os.environ.get(DSN_ENV)
    if not dsn:
        print(f"peyto-load: {DSN_ENV} is not set", file=sys.stderr)
        return EXIT_BAD_INPUT
    try:
        with connect(dsn) as conn:  # one transaction: all rows or none
            count = load_file(conn, args.file, args.dataset, args.loaded_at, target=target)
    except ObservationFileError as exc:
        print(f"peyto-load: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except psycopg.OperationalError as exc:
        print(f"peyto-load: cannot reach the database: {_first_line(exc)}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except psycopg.Error as exc:
        print(f"peyto-load: database error: {_first_line(exc)}", file=sys.stderr)
        return EXIT_DB_ERROR
    print(f"peyto-load: loaded {count} rows into {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
