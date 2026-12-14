"""Model plugin contract: capabilities, forecast inputs/outputs and the Forecaster protocol."""

from __future__ import annotations

import dataclasses
import itertools
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol, Self, runtime_checkable

import pyarrow as pa
import pyarrow.compute as pc
import pydantic

from peyto.timegrid.period import to_utc, validate_tz

__all__ = [
    "TS_UTC",
    "ArtifactManifest",
    "Capabilities",
    "ForecastInputs",
    "ForecastOutput",
    "Forecaster",
    "InsufficientHistoryError",
    "LeakageError",
    "check_future_coverage",
    "output_schema",
    "quantile_column",
    "value_columns",
]

_REQUIRED_HISTORY_COLUMNS = ("series_id", "ds", "y")
_PERCENT = 100
TS_UTC = pa.timestamp("us", tz="UTC")


class LeakageError(ValueError):
    """History contains rows after the origin."""


class InsufficientHistoryError(ValueError):
    """A series is too short for this model."""


@dataclass(frozen=True)
class Capabilities:
    """What a model can do; used to validate specs against plugins."""

    requires_fit: bool
    global_model: bool
    past_covariates: bool
    future_covariates: bool
    static_covariates: bool
    output: Literal["point", "quantile", "samples"]
    strategy: Literal["recursive", "direct", "multi_output"] = "multi_output"
    max_lag: int | None = None
    max_horizon: int | None = None
    min_history: int = 1
    hardware: Literal["cpu", "gpu", "either"] = "cpu"
    deterministic: bool = True

    def to_json(self) -> dict[str, Any]:
        """JSON-ready form, as the model runner's ``describe`` prints it."""
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Self:
        """Rebuild capabilities written by :meth:`to_json`; unknown keys are ignored."""
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})


@dataclass(frozen=True)
class ForecastInputs:
    """Validated inputs for one fit or predict call.

    ``origin`` and ``targets`` are normalised to UTC on construction.

    History rules:
    - ``series_id`` must be string-typed with no nulls
    - ``y`` must be float-typed with no nulls (missing values are absent rows)
    - ``(series_id, ds)`` pairs must be unique

    Raises:
        ValueError: On naive datetimes, malformed history, bad targets/steps, unknown tz,
            or history hygiene violations (see rules above).
        LeakageError: If any history row is after the origin.
    """

    history: pa.Table
    origin: datetime
    targets: tuple[datetime, ...]
    steps_ahead: tuple[int, ...]
    tz: str = "UTC"
    future: pa.Table | None = None
    static: pa.Table | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "origin", to_utc(self.origin))
        object.__setattr__(self, "targets", tuple(to_utc(t) for t in self.targets))
        self._check_history()
        self._check_targets()
        self._check_steps()
        validate_tz(self.tz)

    def _check_history(self) -> None:
        schema = self.history.schema
        for col in _REQUIRED_HISTORY_COLUMNS:
            if col not in schema.names:
                raise ValueError(f"history is missing required column {col!r}")
        # series_id must be string-typed with no nulls
        sid_type = schema.field("series_id").type
        if not (pa.types.is_string(sid_type) or pa.types.is_large_string(sid_type)):
            raise ValueError(f"history column 'series_id' must be string-typed (got {sid_type})")
        sid_col = self.history["series_id"]
        if sid_col.null_count:
            bad = _first_null_indices(sid_col)
            raise ValueError(f"history column 'series_id' has null values at indices: {bad}")
        # y must be floating with no nulls (missing = absent row)
        y_type = schema.field("y").type
        if not (pa.types.is_float32(y_type) or pa.types.is_float64(y_type)):
            raise ValueError(f"history column 'y' must be float-typed (got {y_type})")
        y_col = self.history["y"]
        if y_col.null_count:
            bad = _first_null_indices(y_col)
            raise ValueError(f"history column 'y' has null values at indices: {bad}")
        ds_type = schema.field("ds").type
        if not (pa.types.is_timestamp(ds_type) and ds_type.tz is not None):
            raise ValueError(f"history column 'ds' must be a tz-aware timestamp, got {ds_type}")
        if ds_type != TS_UTC:
            # Plugins always see microsecond UTC timestamps; finer values are floored.
            options = pc.CastOptions(target_type=TS_UTC, allow_time_truncate=True)
            ds = self.history["ds"].cast(options=options)
            history = self.history.set_column(schema.get_field_index("ds"), "ds", ds)
            object.__setattr__(self, "history", history)
        if self.history.num_rows:
            # (series_id, ds) pairs must be unique
            _check_unique_series_ds(self.history)
            latest = pc.max(self.history["ds"]).as_py()
            if latest > self.origin:
                raise LeakageError(
                    f"history contains rows after origin {self.origin.isoformat()} "
                    f"(latest {latest.isoformat()})"
                )

    def _check_targets(self) -> None:
        targets = self.targets
        if not targets:
            raise ValueError("targets must not be empty")
        if any(b <= a for a, b in itertools.pairwise(targets)):
            raise ValueError("targets must be strictly increasing")
        if targets[0] <= self.origin:
            raise ValueError("every target must be after the origin")

    def _check_steps(self) -> None:
        steps = self.steps_ahead
        if len(steps) != len(self.targets):
            raise ValueError("steps_ahead must have the same length as targets")
        if any(b <= a for a, b in itertools.pairwise(steps)):
            raise ValueError("steps_ahead must be strictly increasing")
        if steps[0] < 1:
            raise ValueError("steps_ahead must start at 1 or more")

    @property
    def horizon(self) -> int:
        """Number of target periods."""
        return len(self.targets)

    @property
    def future_steps_required(self) -> int:
        """Steps a recursive model rolls through: ``max(steps_ahead)`` (gap included)."""
        return self.steps_ahead[-1]


_MAX_REPORTED = 10


def _first_null_indices(column: pa.ChunkedArray[Any]) -> str:
    """Return a string listing up to ``_MAX_REPORTED`` null indices."""
    null_mask = pc.is_null(column)
    indices = pc.indices_nonzero(null_mask)
    shown = indices.slice(0, min(len(indices), _MAX_REPORTED)).to_pylist()
    return ", ".join(str(i) for i in shown)


def _check_unique_series_ds(table: pa.Table) -> None:
    """Raise ValueError if any (series_id, ds) pair appears more than once."""
    grouped = table.group_by(["series_id", "ds"]).aggregate([([], "count_all")])
    counts = grouped.column("count_all")
    dup_mask = pc.greater(counts, pa.scalar(1, type=pa.int64()))
    if not pc.any(dup_mask).as_py():
        return
    dup_keys = grouped.filter(dup_mask).select(["series_id", "ds"])
    # Sort for deterministic output
    order = pc.sort_indices(dup_keys, sort_keys=[("series_id", "ascending"), ("ds", "ascending")])
    dup_keys = dup_keys.take(order)
    total = dup_keys.num_rows
    # Slice to first _MAX_REPORTED before converting to Python
    shown_keys = dup_keys.slice(0, _MAX_REPORTED)
    sids = shown_keys["series_id"].to_pylist()
    ds_vals = shown_keys["ds"].to_pylist()
    pairs = []
    for sid, ds in zip(sids, ds_vals, strict=True):
        ds_str = ds.isoformat() if ds is not None and hasattr(ds, "isoformat") else str(ds)
        pairs.append(f"({sid}, {ds_str})")
    shown = ", ".join(pairs)
    more = f" (+{total - _MAX_REPORTED} more)" if total > _MAX_REPORTED else ""
    raise ValueError(f"history has duplicate (series_id, ds) pairs: {shown}{more}")


def check_future_coverage(inputs: ForecastInputs, columns: Sequence[str]) -> None:
    """Check that ``inputs.future`` covers every series and step ``1..future_steps_required``.

    The future frame is keyed by ``(series_id, h)``; a recursive model reads row ``h`` at
    step ``h``, including the steps spent crossing the gap, so all of them must be present.

    Args:
        inputs: Forecast inputs; ``history`` defines the series, ``steps_ahead`` the steps.
        columns: Covariate columns the model reads from the future frame.

    Raises:
        ValueError: If there is no future frame, key or covariate columns are missing, or
            some ``(series_id, h)`` pairs are absent.
    """
    future = inputs.future
    if future is None:
        raise ValueError("inputs.future is required but missing")
    missing_cols = [c for c in ("series_id", "h", *columns) if c not in future.column_names]
    if missing_cols:
        raise ValueError(f"future is missing required columns {missing_cols}")
    _check_future_values(future, columns)
    keys = list(zip(future["series_id"].to_pylist(), future["h"].to_pylist(), strict=True))
    present = set(keys)
    if len(present) != len(keys):
        counts = Counter(keys)
        dupes = sorted((k for k, n in counts.items() if n > 1), key=str)
        raise ValueError(f"future has duplicate (series_id, h) keys: {_format_pairs(dupes)}")
    series = sorted(str(s) for s in set(inputs.history["series_id"].to_pylist()))
    absent = [
        (sid, h)
        for sid in series
        for h in range(1, inputs.future_steps_required + 1)
        if (sid, h) not in present
    ]
    if absent:
        raise ValueError(f"future lacks (series_id, h) rows: {_format_pairs(absent)}")


def _format_pairs(pairs: Sequence[tuple[Any, Any]]) -> str:
    shown = ", ".join(str(pair) for pair in pairs[:_MAX_REPORTED])
    more = f" (+{len(pairs) - _MAX_REPORTED} more)" if len(pairs) > _MAX_REPORTED else ""
    return f"{shown}{more}"


def _check_future_values(future: pa.Table, columns: Sequence[str]) -> None:
    """Reject nulls in the key columns and in the declared covariate columns."""
    for name in ("series_id", "h"):
        if future[name].null_count:
            raise ValueError(f"future has null values in key column {name!r}")
    for name in columns:
        nulls = pc.is_null(future[name]).to_pylist()
        if any(nulls):
            bad = [
                (sid, h)
                for sid, h, is_null in zip(
                    future["series_id"].to_pylist(), future["h"].to_pylist(), nulls, strict=True
                )
                if is_null
            ]
            raise ValueError(
                f"future has null values in column {name!r} at (series_id, h): {_format_pairs(bad)}"
            )


def quantile_column(q: float) -> str:
    """Column name for quantile ``q`` (0.1 -> ``q10``).

    Raises:
        ValueError: If ``q`` is outside (0, 1) or not a whole percent.
    """
    if not 0 < q < 1:
        raise ValueError(f"quantile must be in (0, 1), got {q}")
    pct = round(q * _PERCENT)
    if pct < 1 or abs(q * _PERCENT - pct) > 1e-9:
        raise ValueError(f"quantile must be a whole percent, got {q}")
    return f"q{pct:02d}"


def value_columns(quantiles: Sequence[float]) -> tuple[str, ...]:
    """Names of the forecast value columns: ``mean`` then one per quantile, in order.

    Raises:
        ValueError: On invalid quantiles.
    """
    return ("mean", *(quantile_column(q) for q in quantiles))


def output_schema(quantiles: Sequence[float]) -> pa.Schema:
    """Arrow schema of a forecast table with one column per quantile, in the given order.

    Raises:
        ValueError: On invalid or duplicate quantiles.
    """
    names = [quantile_column(q) for q in quantiles]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate quantiles: {list(quantiles)}")
    fields: list[pa.Field[Any]] = [
        pa.field("series_id", pa.string()),
        pa.field("origin", TS_UTC),
        pa.field("ds", TS_UTC),
        pa.field("h", pa.int32()),
        pa.field("mean", pa.float64()),
    ]
    fields.extend(pa.field(n, pa.float64()) for n in names)
    return pa.schema(fields)


@dataclass(frozen=True)
class ForecastOutput:
    """Forecast table together with the quantiles it contains."""

    table: pa.Table
    quantiles: tuple[float, ...]

    def __post_init__(self) -> None:
        expected = output_schema(self.quantiles)
        if not self.table.schema.equals(expected):
            raise ValueError(f"table schema does not match expected:\n{expected}")


@dataclass(frozen=True)
class ArtifactManifest:
    """Describes a saved model artifact."""

    files: Mapping[str, str]
    plugin: str
    plugin_version: str
    params: Mapping[str, Any]
    extra: Mapping[str, Any] = field(default_factory=dict)

    def file_path(self, directory: str | Path, key: str) -> Path:
        """The path of the artifact file named ``key``, inside ``directory``.

        The manifest comes from a stored artifact, so a file name that is absolute or climbs out
        of ``directory`` (``..``, a symlink) is refused instead of being read.

        Raises:
            KeyError: If the manifest names no such file.
            ValueError: If the file name leaves ``directory``.
        """
        name = self.files[key]
        root = Path(directory).resolve()
        path = (root / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(root):
            raise ValueError(f"artifact file {key!r} is outside the artifact directory: {name!r}")
        return path

    def to_json(self) -> dict[str, Any]:
        """The manifest as a JSON-ready dict."""
        return {
            "files": dict(self.files),
            "plugin": self.plugin,
            "plugin_version": self.plugin_version,
            "params": dict(self.params),
            "extra": dict(self.extra),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Self:
        """Rebuild a manifest written by :meth:`to_json`.

        Raises:
            KeyError: If a required field is missing.
        """
        return cls(
            files=data["files"],
            plugin=data["plugin"],
            plugin_version=data["plugin_version"],
            params=data["params"],
            extra=data.get("extra", {}),
        )


@runtime_checkable
class Forecaster(Protocol):
    """Model plugin contract.

    Optional classmethod hook: ``conformance_instance(cls) -> Self``.

    When present, the conformance gate uses this hook to build plugin instances instead of
    calling ``cls()`` directly. This allows plugins that need config or pretrained weights
    at init to pass the gate without making it depend on the network.

    When absent, the gate falls back to ``cls()``. Existing plugins are unaffected.
    """

    name: ClassVar[str]
    version: ClassVar[str]
    capabilities: ClassVar[Capabilities]
    params_schema: ClassVar[type[pydantic.BaseModel]]

    def fit(self, inputs: ForecastInputs, *, seed: int | None = None) -> Self:
        """Fit on ``inputs.history`` and return the fitted model."""
        ...

    def predict(
        self, inputs: ForecastInputs, *, quantiles: Sequence[float] = (0.5,)
    ) -> ForecastOutput:
        """Forecast ``inputs.targets`` for every series."""
        ...

    def save(self, directory: str) -> ArtifactManifest:
        """Persist the model into ``directory``."""
        ...

    @classmethod
    def load(cls, directory: str, manifest: ArtifactManifest) -> Self:
        """Restore a model saved by :meth:`save`."""
        ...
