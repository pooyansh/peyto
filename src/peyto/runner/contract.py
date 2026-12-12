"""The runner contract: request and result documents, exit codes and atomic JSON writes.

A model run is described by a ``RunRequest`` (``in/request.json``) and answered by a
``RunResult`` (``out/result.json``). The contract is versioned ``MAJOR.MINOR``: a reader supports
a set of majors, minors only add optional keys, and unknown keys are ignored.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal

from peyto.timegrid import to_utc

__all__ = [
    "CONTRACT_VERSION",
    "MAX_ERROR_CHARS",
    "SUPPORTED_MAJORS",
    "ContractError",
    "ErrorInfo",
    "ExitCode",
    "Fold",
    "Op",
    "Role",
    "RunRequest",
    "RunResult",
    "canonical_json",
    "check_contract",
    "format_ts",
    "write_json_atomic",
]

CONTRACT_VERSION = "1.0"
SUPPORTED_MAJORS = frozenset({1})
MAX_ERROR_CHARS = 2000
# Keys that are not part of a run's identity: where it writes, what it may reuse, how long it
# may take, and which launch it is.
_NON_FINGERPRINT_KEYS = ("run_key", "reuse", "wall_seconds", "launch_id")

Op = Literal["fit", "fit_incremental", "predict", "folds"]
Role = Literal["train", "candidate", "champion", "predict"]
Status = Literal["ok", "error"]


class ContractError(ValueError):
    """A request or result does not follow the contract."""


class ExitCode(IntEnum):
    """Process exit codes of ``peyto-model-runner run``."""

    OK = 0
    BAD_REQUEST = 2
    PLUGIN = 3
    INPUT = 4
    MODEL = 5
    OUTPUT = 6
    TIMEOUT = 7
    TERMINATED = 143


def format_ts(value: datetime) -> str:
    """A UTC instant as ISO text ending in ``Z`` (microsecond precision when needed)."""
    return to_utc(value).isoformat().replace("+00:00", "Z")


def _parse_ts(text: str) -> datetime:
    return to_utc(datetime.fromisoformat(text))


def canonical_json(data: Any) -> bytes:
    """Deterministic JSON bytes: sorted keys, no whitespace."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def check_contract(version: str) -> None:
    """Accept a contract version whose major is supported.

    Raises:
        ContractError: If ``version`` is malformed or its major is not supported.
    """
    try:
        major = int(str(version).split(".", 1)[0])
    except ValueError as exc:
        raise ContractError(f"malformed contract version {version!r}") from exc
    if major not in SUPPORTED_MAJORS:
        raise ContractError(f"unsupported contract version {version!r}")


def write_json_atomic(path: Path, data: Any) -> None:
    """Write ``data`` as JSON so readers see the old file or the whole new one, never half.

    The data goes to a temporary file in the same directory, is flushed to disk, then replaces
    ``path``. Nothing is left behind when a step fails.
    """
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class Fold:
    """One backtest fold: the origin, what to forecast and where its history starts."""

    origin: datetime
    targets: tuple[datetime, ...]
    steps_ahead: tuple[int, ...]
    history_start: datetime | None = None

    def to_json(self) -> dict[str, Any]:
        """The fold as a JSON-ready dict."""
        return {
            "origin": format_ts(self.origin),
            "targets": [format_ts(t) for t in self.targets],
            "steps_ahead": list(self.steps_ahead),
            "history_start": None if self.history_start is None else format_ts(self.history_start),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Fold:
        """Parse a fold written by :meth:`to_json`.

        Raises:
            ContractError: If a field is missing or malformed.
        """
        try:
            start = data.get("history_start")
            return cls(
                origin=_parse_ts(data["origin"]),
                targets=tuple(_parse_ts(t) for t in data["targets"]),
                steps_ahead=tuple(int(s) for s in data["steps_ahead"]),
                history_start=None if start is None else _parse_ts(start),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError(f"bad fold: {exc}") from exc


@dataclass(frozen=True)
class RunRequest:
    """What to run: one fit, incremental fit, predict, or a batch of backtest folds."""

    op: Op
    role: Role
    run_key: str
    model_identity: str
    plugin: str
    plugin_version: str
    params: Mapping[str, Any] = field(default_factory=dict)
    seed: int | None = None
    quantiles: tuple[float, ...] = (0.5,)
    budget: Mapping[str, float] = field(default_factory=dict)
    origin: datetime | None = None
    targets: tuple[datetime, ...] = ()
    steps_ahead: tuple[int, ...] = ()
    tz: str = "UTC"
    folds: tuple[Fold, ...] = ()
    artifact_id: str | None = None
    reuse: tuple[str, ...] = ()
    wall_seconds: int | None = None
    contract: str = CONTRACT_VERSION

    def to_json(self) -> dict[str, Any]:
        """The request as the JSON document of ``in/request.json``."""
        return {
            "contract": self.contract,
            "op": self.op,
            "role": self.role,
            "run_key": self.run_key,
            "model_identity": self.model_identity,
            "plugin": {"name": self.plugin, "version": self.plugin_version},
            "params": dict(self.params),
            "seed": self.seed,
            "quantiles": list(self.quantiles),
            "budget": dict(self.budget),
            "inputs": {
                "origin": None if self.origin is None else format_ts(self.origin),
                "targets": [format_ts(t) for t in self.targets],
                "steps_ahead": list(self.steps_ahead),
                "tz": self.tz,
            },
            "folds": [f.to_json() for f in self.folds],
            "artifact_id": self.artifact_id,
            "reuse": list(self.reuse),
            "wall_seconds": self.wall_seconds,
        }

    def fingerprint_payload(self) -> bytes:
        """Canonical JSON of the request without ``run_key``, ``reuse`` and ``wall_seconds``."""
        document = self.to_json()
        for key in _NON_FINGERPRINT_KEYS:
            document.pop(key, None)
        return canonical_json(document)

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> RunRequest:
        """Parse ``in/request.json``; unknown keys of a supported major are ignored.

        Raises:
            ContractError: If the contract major is unsupported or a field is malformed.
        """
        check_contract(str(data.get("contract", "")))
        try:
            plugin = data["plugin"]
            inputs = data.get("inputs") or {}
            origin = inputs.get("origin")
            return cls(
                op=data["op"],
                role=data["role"],
                run_key=str(data["run_key"]),
                model_identity=str(data["model_identity"]),
                plugin=str(plugin["name"]),
                plugin_version=str(plugin["version"]),
                params=dict(data.get("params") or {}),
                seed=data.get("seed"),
                quantiles=tuple(float(q) for q in data.get("quantiles", (0.5,))),
                budget={str(k): float(v) for k, v in (data.get("budget") or {}).items()},
                origin=None if origin is None else _parse_ts(origin),
                targets=tuple(_parse_ts(t) for t in inputs.get("targets", ())),
                steps_ahead=tuple(int(s) for s in inputs.get("steps_ahead", ())),
                tz=str(inputs.get("tz", "UTC")),
                folds=tuple(Fold.from_json(f) for f in data.get("folds", ())),
                artifact_id=data.get("artifact_id"),
                reuse=tuple(str(r) for r in data.get("reuse", ())),
                wall_seconds=data.get("wall_seconds"),
                contract=str(data["contract"]),
            )
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            if isinstance(exc, ContractError):
                raise
            raise ContractError(f"bad request: {exc!r}") from exc


@dataclass(frozen=True)
class ErrorInfo:
    """Why a run failed: a category (see ``ExitCode``), the exception type and its message."""

    category: str
    type: str
    message: str

    def __post_init__(self) -> None:
        if len(self.message) > MAX_ERROR_CHARS:
            object.__setattr__(self, "message", self.message[:MAX_ERROR_CHARS])

    def to_json(self) -> dict[str, str]:
        """The error as a JSON-ready dict."""
        return {"category": self.category, "type": self.type, "message": self.message}


@dataclass(frozen=True)
class RunResult:
    """``out/result.json``: the source of truth for how a run ended."""

    op: Op
    role: Role
    status: Status
    plugin: Mapping[str, str] = field(default_factory=dict)
    outputs: Mapping[str, Any] = field(default_factory=dict)
    artifact_manifest: Mapping[str, Any] | None = None
    folds_done: tuple[str, ...] = ()
    folds_reused: tuple[str, ...] = ()
    environment: Mapping[str, Any] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    error: ErrorInfo | None = None
    contract: str = CONTRACT_VERSION

    def to_json(self) -> dict[str, Any]:
        """The result as the JSON document of ``out/result.json``."""
        return {
            "contract": self.contract,
            "op": self.op,
            "role": self.role,
            "status": self.status,
            "plugin": dict(self.plugin),
            "outputs": dict(self.outputs),
            "artifact_manifest": (
                None if self.artifact_manifest is None else dict(self.artifact_manifest)
            ),
            "folds_done": list(self.folds_done),
            "folds_reused": list(self.folds_reused),
            "environment": dict(self.environment),
            "elapsed_seconds": self.elapsed_seconds,
            "error": None if self.error is None else self.error.to_json(),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> RunResult:
        """Parse ``out/result.json``.

        Raises:
            ContractError: If the contract major is unsupported or a field is malformed.
        """
        check_contract(str(data.get("contract", "")))
        try:
            error = data.get("error")
            return cls(
                op=data["op"],
                role=data["role"],
                status=data["status"],
                plugin=dict(data.get("plugin") or {}),
                outputs=dict(data.get("outputs") or {}),
                artifact_manifest=data.get("artifact_manifest"),
                folds_done=tuple(str(f) for f in data.get("folds_done", ())),
                folds_reused=tuple(str(f) for f in data.get("folds_reused", ())),
                environment=dict(data.get("environment") or {}),
                elapsed_seconds=float(data.get("elapsed_seconds", 0.0)),
                error=(
                    None
                    if error is None
                    else ErrorInfo(
                        str(error["category"]), str(error["type"]), str(error["message"])
                    )
                ),
                contract=str(data["contract"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError(f"bad result: {exc!r}") from exc
