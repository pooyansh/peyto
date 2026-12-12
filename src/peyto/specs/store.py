"""Spec storage: immutable, content-addressed versions in ``core.specs``/``core.spec_versions``.

Registration validates first and writes nothing on error. Identical content (by sha256 of
its canonical JSON) is idempotent; any change appends a new version. The first
registration of a name also creates its forecast partitions (api_role holds EXECUTE).
"""

from __future__ import annotations

import builtins
import hashlib
import json
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import psycopg
import yaml

from peyto.contracts import Forecaster
from peyto.partitions import ensure_rolling_window, granularity_from_grid
from peyto.publish import register_spec
from peyto.specs.model import ForecastSpec
from peyto.specs.validation import FeatureCatalog, ValidationReport, validate_spec
from peyto.timegrid import CalendarSource, build_grid

if TYPE_CHECKING:
    from peyto.plugins.catalog import PluginCatalog

__all__ = [
    "RegisterResult",
    "SpecInvalid",
    "SpecNotFound",
    "SpecStore",
    "SpecVersion",
    "canonical_json",
    "config_hash",
    "content_hash",
    "load_spec_yaml",
    "parse_spec_yaml",
]

SUB_DAILY_AHEAD = timedelta(days=7)
COARSE_AHEAD = timedelta(days=92)  # about three months

_COLUMNS = "spec_name, version, content, content_hash, submitted_by, created_at"
_VCOLUMNS = ", ".join(f"v.{c.strip()}" for c in _COLUMNS.split(","))


class SpecInvalid(Exception):
    """Registration refused: the spec failed validation; nothing was written."""

    def __init__(self, report: ValidationReport) -> None:
        self.report = report
        super().__init__("; ".join(f"{i.path}: {i.message}" for i in report.issues))


class SpecNotFound(LookupError):
    """No such spec (or version)."""


@dataclass(frozen=True)
class SpecVersion:
    """One immutable stored version of a spec."""

    name: str
    version: int
    content: dict[str, Any]
    content_hash: bytes
    submitted_by: str | None
    created_at: datetime

    def to_spec(self) -> ForecastSpec:
        """The stored content as a model."""
        return ForecastSpec.model_validate(self.content)


def _content(spec: ForecastSpec) -> dict[str, Any]:
    # Unset optional blocks are omitted so adding a new optional field never changes the
    # hash (and so the version) of specs registered before it existed.
    exclude = {"retrain"} if spec.retrain is None else None
    return spec.model_dump(mode="json", by_alias=True, exclude=exclude)


def _canonical(blob: Any) -> str:
    return json.dumps(blob, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_json(spec: ForecastSpec) -> str:
    """Deterministic JSON for hashing: sorted keys, no whitespace, aliases, JSON-mode values."""
    return _canonical(_content(spec))


def content_hash(spec: ForecastSpec) -> bytes:
    """sha256 of the spec's canonical JSON."""
    return hashlib.sha256(canonical_json(spec).encode("utf-8")).digest()


def config_hash(spec: ForecastSpec) -> str:
    """Hex sha256 of the canonical JSON of the backtest block plus the model block.

    Two specs with the same hash are scored identically, so a backtest of one is valid
    evidence for the other.
    """
    blob = {
        "backtest": spec.backtest.model_dump(mode="json"),
        "model": spec.model.model_dump(mode="json"),
    }
    return hashlib.sha256(_canonical(blob).encode("utf-8")).hexdigest()


class _SpecYamlLoader(yaml.SafeLoader):
    """YAML 1.2-style booleans: only true/false, so the spec key ``on`` stays a string."""


_SpecYamlLoader.yaml_implicit_resolvers = {
    ch: [(tag, rx) for tag, rx in resolvers if tag != "tag:yaml.org,2002:bool"]
    for ch, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_SpecYamlLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
)


def parse_spec_yaml(text: str) -> Any:
    """Parse spec YAML (``on:`` stays the string key ``on``, not a boolean)."""
    return yaml.load(text, Loader=_SpecYamlLoader)


def load_spec_yaml(text: str) -> ForecastSpec:
    """Parse spec YAML into a model.

    Raises:
        ValueError: If the YAML is not a mapping or fails model validation (pydantic's
            ValidationError is a ValueError).
    """
    loaded = parse_spec_yaml(text)
    if not isinstance(loaded, dict):
        raise ValueError("spec YAML must be a mapping")
    return ForecastSpec.model_validate(loaded)


def _row(row: tuple[Any, ...]) -> SpecVersion:
    return SpecVersion(
        name=row[0],
        version=row[1],
        content=row[2],
        content_hash=bytes(row[3]),
        submitted_by=row[4],
        created_at=row[5],
    )


@dataclass(frozen=True)
class RegisterResult:
    """Outcome of :meth:`SpecStore.register`: the stored version and whether it is new."""

    version: SpecVersion
    created: bool


class SpecStore:
    """Stateless operations on spec storage; every call takes the connection to use."""

    def register(
        self,
        conn: psycopg.Connection[Any],
        spec: ForecastSpec,
        *,
        submitted_by: str,
        plugins: Mapping[str, type[Forecaster]],
        calendars: CalendarSource | None = None,
        features: FeatureCatalog | None = None,
        at: datetime | None = None,
        catalog: PluginCatalog | None = None,
        compute_profiles: Collection[str] | None = None,
    ) -> RegisterResult:
        """Validate and store ``spec``; idempotent on identical content.

        ``at`` anchors the initial partition window (default: now, UTC). ``catalog`` and
        ``compute_profiles`` are passed to :func:`validate_spec`.

        Raises:
            SpecInvalid: If validation reports any issue (nothing is written).
        """
        report = validate_spec(
            spec,
            plugins=plugins,
            calendars=calendars,
            features=features,
            catalog=catalog,
            compute_profiles=compute_profiles,
        )
        if not report.ok:
            raise SpecInvalid(report)
        name = spec.metadata.name
        digest = content_hash(spec)
        with conn.transaction():
            created = self._lock_spec(conn, name)
            existing = conn.execute(
                f"SELECT {_COLUMNS} FROM core.spec_versions"
                " WHERE spec_name = %s AND content_hash = %s",
                (name, digest),
            ).fetchone()
            if existing is not None:
                return RegisterResult(_row(existing), created=False)
            row = conn.execute(
                "UPDATE core.specs SET latest_version = latest_version + 1 WHERE name = %s"
                " RETURNING latest_version",
                (name,),
            ).fetchone()
            assert row is not None
            stored = conn.execute(
                "INSERT INTO core.spec_versions"
                " (spec_name, version, content, content_hash, submitted_by)"
                f" VALUES (%s, %s, %s::jsonb, %s, %s) RETURNING {_COLUMNS}",
                (name, row[0], canonical_json(spec), digest, submitted_by),
            ).fetchone()
            assert stored is not None
            if created:
                self._create_partitions(conn, spec, calendars, at)
            return RegisterResult(_row(stored), created=True)

    @staticmethod
    def _lock_spec(conn: psycopg.Connection[Any], name: str) -> bool:
        """Insert-if-absent then row-lock the spec; True if this call created it."""
        inserted = conn.execute(
            "INSERT INTO core.specs (name, latest_version) VALUES (%s, 0)"
            " ON CONFLICT (name) DO NOTHING RETURNING name",
            (name,),
        ).fetchone()
        conn.execute("SELECT 1 FROM core.specs WHERE name = %s FOR UPDATE", (name,)).fetchone()
        return inserted is not None

    @staticmethod
    def _create_partitions(
        conn: psycopg.Connection[Any],
        spec: ForecastSpec,
        calendars: CalendarSource | None,
        at: datetime | None,
    ) -> None:
        moment = at if at is not None else datetime.now(UTC)
        grid = build_grid(spec.time.grid, spec.time.timezone, calendars)
        granularity = granularity_from_grid(grid, moment)
        name = spec.metadata.name
        register_spec(conn, name, granularity)
        ahead = SUB_DAILY_AHEAD if granularity == "day" else COARSE_AHEAD
        ensure_rolling_window(conn, name, grid, at=moment, ahead=ahead)

    def get(
        self, conn: psycopg.Connection[Any], name: str, version: int | None = None
    ) -> SpecVersion:
        """A stored version (latest when ``version`` is None).

        Raises:
            SpecNotFound: If the spec or version does not exist.
        """
        if version is None:
            query = (
                f"SELECT {_VCOLUMNS} FROM core.spec_versions v JOIN core.specs s"
                " ON s.name = v.spec_name AND s.latest_version = v.version"
                " WHERE v.spec_name = %s"
            )
            params: tuple[Any, ...] = (name,)
        else:
            query = (
                f"SELECT {_COLUMNS} FROM core.spec_versions WHERE spec_name = %s AND version = %s"
            )
            params = (name, version)
        row = conn.execute(query, params).fetchone()
        if row is None:
            suffix = "" if version is None else f" version {version}"
            raise SpecNotFound(f"spec {name!r}{suffix} not found")
        return _row(row)

    def list(self, conn: psycopg.Connection[Any]) -> builtins.list[SpecVersion]:
        """The latest version of every spec, by name."""
        rows = conn.execute(
            f"SELECT {_VCOLUMNS} FROM core.spec_versions v JOIN core.specs s"
            " ON s.name = v.spec_name AND s.latest_version = v.version ORDER BY v.spec_name"
        ).fetchall()
        return [_row(r) for r in rows]

    def versions(self, conn: psycopg.Connection[Any], name: str) -> builtins.list[SpecVersion]:
        """All versions of a spec, ascending.

        Raises:
            SpecNotFound: If the spec has no versions.
        """
        rows = conn.execute(
            f"SELECT {_COLUMNS} FROM core.spec_versions WHERE spec_name = %s ORDER BY version",
            (name,),
        ).fetchall()
        if not rows:
            raise SpecNotFound(f"spec {name!r} not found")
        return [_row(r) for r in rows]
