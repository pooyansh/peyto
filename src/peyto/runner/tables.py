"""Arrow IPC tables of a run directory, input fingerprints and per-fold fingerprints.

Tables are written in the Arrow IPC *file* format with zstd-compressed buffers: the schema
round-trips exactly (tz-aware ``timestamp[us, UTC]``, ``string``, ``int32``), and a reader needs
no decode step.
"""

from __future__ import annotations

import errno
import hashlib
import mmap
import os
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc

from peyto.contracts import TS_UTC, ForecastInputs
from peyto.runner.contract import ContractError, Fold, RunRequest, canonical_json, format_ts

__all__ = [
    "FUTURE_FILE",
    "HISTORY_FILE",
    "STATIC_FILE",
    "InputTables",
    "fold_fingerprint",
    "input_fingerprint",
    "open_regular",
    "read_inputs",
    "read_table",
    "read_tables",
    "slice_fold",
    "slice_history",
    "table_bytes",
    "write_inputs",
    "write_table",
    "write_tables",
]

HISTORY_FILE = "history.arrow"
FUTURE_FILE = "future.arrow"
STATIC_FILE = "static.arrow"
_INPUT_FILES = (FUTURE_FILE, HISTORY_FILE, STATIC_FILE)
_IPC_OPTIONS = ipc.IpcWriteOptions(compression="zstd")
_CHUNK = 1 << 20


@dataclass(frozen=True)
class InputTables:
    """The tables of a run's ``in/`` directory; ``future`` and ``static`` are optional."""

    history: pa.Table
    future: pa.Table | None = None
    static: pa.Table | None = None


def write_table(path: Path, table: pa.Table) -> None:
    """Write ``table`` to ``path`` as an Arrow IPC file with zstd buffers."""
    with (
        pa.OSFile(str(path), "wb") as sink,
        ipc.new_file(sink, table.schema, options=_IPC_OPTIONS) as writer,
    ):
        writer.write_table(table)


def open_regular(path: Path) -> int:
    """Open ``path`` read-only and return the descriptor, only if it is a regular file.

    The open never follows a symlink and never blocks (a FIFO with no writer would block a plain
    ``open``); the type is checked on the descriptor itself, so nothing can be swapped in
    between the check and the read.

    Raises:
        ContractError: If ``path`` is a symlink, is not a regular file, or cannot be opened.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ContractError(f"refusing symlink {path.name}") from exc
        raise ContractError(f"cannot read {path.name}: {exc}") from exc
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ContractError(f"refusing {path.name}: not a regular file")
    return fd


def read_table(path: Path) -> pa.Table:
    """Read an Arrow IPC file written by :func:`write_table` (memory-mapped).

    Raises:
        ContractError: If ``path`` is a symlink or other non-regular file, or is not a readable
            IPC file.
    """
    fd = open_regular(path)
    try:
        if os.fstat(fd).st_size == 0:
            raise ContractError(f"cannot read table {path.name}: empty file")
        # Not closed on purpose: uncompressed buffers may still point into the mapping.
        mapping = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
    except (OSError, ValueError) as exc:
        raise ContractError(f"cannot read table {path.name}: {exc}") from exc
    finally:
        os.close(fd)
    try:
        return ipc.open_file(pa.BufferReader(pa.py_buffer(mapping))).read_all()
    except (pa.ArrowInvalid, OSError) as exc:
        raise ContractError(f"cannot read table {path.name}: {exc}") from exc


def table_bytes(table: pa.Table) -> bytes:
    """The IPC bytes of ``table`` with its chunks combined, so equal rows give equal bytes."""
    sink = pa.BufferOutputStream()
    with ipc.new_file(sink, table.schema, options=_IPC_OPTIONS) as writer:
        writer.write_table(table.combine_chunks())
    return bytes(sink.getvalue().to_pybytes())


def _refuse_symlink(path: Path) -> None:
    if path.is_symlink():
        raise ContractError(f"refusing symlink {path.name}")


def write_tables(
    directory: Path,
    history: pa.Table,
    future: pa.Table | None = None,
    static: pa.Table | None = None,
) -> None:
    """Write the input tables into ``directory`` (absent ones are not written)."""
    write_table(directory / HISTORY_FILE, history)
    if future is not None:
        write_table(directory / FUTURE_FILE, future)
    if static is not None:
        write_table(directory / STATIC_FILE, static)


def write_inputs(directory: Path, inputs: ForecastInputs) -> None:
    """Write the tables of ``inputs``; origin, targets, steps and tz travel in the request."""
    write_tables(directory, inputs.history, inputs.future, inputs.static)


def read_tables(directory: Path) -> InputTables:
    """Read the input tables of ``directory``.

    Raises:
        ContractError: If the history is missing or a file is unsafe or unreadable.
    """
    history = directory / HISTORY_FILE
    if not history.exists():
        raise ContractError(f"{HISTORY_FILE} is missing from {directory}")

    def optional(name: str) -> pa.Table | None:
        path = directory / name
        return read_table(path) if path.exists() or path.is_symlink() else None

    return InputTables(read_table(history), optional(FUTURE_FILE), optional(STATIC_FILE))


def read_inputs(directory: Path, request: RunRequest) -> ForecastInputs:
    """Build ``ForecastInputs`` from the tables of ``directory`` and the request's origin.

    Raises:
        ContractError: If the request carries no origin or a table is unreadable.
        ValueError: From ``ForecastInputs``, when the data is not valid input.
    """
    if request.origin is None:
        raise ContractError(f"{request.op} request has no origin")
    tables = read_tables(directory)
    return ForecastInputs(
        history=tables.history,
        origin=request.origin,
        targets=request.targets,
        steps_ahead=request.steps_ahead,
        tz=request.tz,
        future=tables.future,
        static=tables.static,
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def input_fingerprint(directory: Path) -> str:
    """sha256 over the sorted ``(name, sha256(file))`` pairs of the input tables present.

    Raises:
        ContractError: If an input table is a symlink.
    """
    digest = hashlib.sha256()
    for name in _INPUT_FILES:
        path = directory / name
        _refuse_symlink(path)
        if path.exists():
            digest.update(canonical_json([name, _file_sha256(path)]))
    return digest.hexdigest()


def slice_history(
    history: pa.Table, start: datetime | None, end: datetime, series: Sequence[str] | None = None
) -> pa.Table:
    """Rows of a pre-read ``history`` with ``start <= ds <= end`` (and in ``series``).

    This is the one rule every fold's history follows, in the worker and in the runner.
    """
    ds = history["ds"]
    keep = pc.less_equal(ds, pa.scalar(end, TS_UTC))
    if start is not None:
        keep = pc.and_(keep, pc.greater_equal(ds, pa.scalar(start, TS_UTC)))
    if series is not None:
        keep = pc.and_(keep, pc.is_in(history["series_id"], pa.array(list(series), pa.string())))
    return history.filter(keep)


def slice_fold(history: pa.Table, fold: Fold) -> pa.Table:
    """The history a fold's fit sees: ``history_start <= ds <= origin``."""
    return slice_history(history, fold.history_start, fold.origin, None)


def fold_fingerprint(history_slice: pa.Table, fold: Fold, request: RunRequest) -> str:
    """Identity of one fold's result: its history slice, the fold and the model's identity.

    The slice, the origin, targets and steps, the model identity, params, seed and quantiles
    all enter, so a fold whose slice did not change keeps its fingerprint when later rows are
    added to the history.
    """
    digest = hashlib.sha256()
    digest.update(table_bytes(history_slice))
    digest.update(
        canonical_json(
            {
                "fold": fold.to_json(),
                "model_identity": request.model_identity,
                "params": dict(request.params),
                "seed": request.seed,
                "quantiles": list(request.quantiles),
                "origin": format_ts(fold.origin),
            }
        )
    )
    return digest.hexdigest()
