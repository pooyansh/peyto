"""Serve settings: own app DSN (``serve_role``), served specs, preload and limits."""

from __future__ import annotations

import os
from collections.abc import Mapping

from pydantic import Field

from peyto.registry.settings import RegistrySettings

__all__ = ["DEFAULT_MAX_SERIES", "DEFAULT_REFRESH_SECONDS", "ServeSettings"]

DEFAULT_MAX_SERIES = 100
DEFAULT_REFRESH_SECONDS = 60.0


def _parse_specs(raw: str) -> tuple[str, ...]:
    specs = tuple(dict.fromkeys(p.strip() for p in raw.split(",") if p.strip()))
    if not specs:
        raise ValueError("PEYTO_SERVE_SPECS must name at least one spec")
    return specs


def _parse_preload(raw: str, specs: tuple[str, ...]) -> dict[str, int]:
    preload: dict[str, int] = {}
    for item in (p.strip() for p in raw.split(",")):
        if not item:
            continue
        spec, sep, number = item.partition("=")
        spec, number = spec.strip(), number.strip()
        if not sep or not spec or not number.isdigit() or int(number) < 1:
            raise ValueError(
                f"invalid PEYTO_SERVE_PRELOAD entry {item!r}: expected spec=<version >= 1>"
            )
        if spec not in specs:
            raise ValueError(
                f"PEYTO_SERVE_PRELOAD names {spec!r}, which is not in PEYTO_SERVE_SPECS"
            )
        if spec in preload:
            raise ValueError(f"PEYTO_SERVE_PRELOAD names {spec!r} twice")
        preload[spec] = int(number)
    return preload


def _parse_number(name: str, raw: str, kind: type[int] | type[float]) -> float:
    try:
        value = kind(raw.strip())
    except ValueError:
        raise ValueError(f"{name} must be a {kind.__name__}, got {raw!r}") from None
    if not value > 0:
        raise ValueError(f"{name} must be > 0, got {raw!r}")
    return float(value)


class ServeSettings(RegistrySettings):
    """Configuration of the serve process.

    The app Postgres (connected to as ``serve_role``) and the registry location are
    independent settings.
    """

    dsn: str
    specs: tuple[str, ...]
    preload: dict[str, int] = Field(default_factory=dict)
    max_series: int = DEFAULT_MAX_SERIES
    refresh_seconds: float = DEFAULT_REFRESH_SECONDS

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ServeSettings:
        """Read ``PEYTO_SERVE_DSN``, ``PEYTO_SERVE_SPECS``, ``PEYTO_SERVE_PRELOAD``,
        ``PEYTO_SERVE_MAX_SERIES`` (default 100), ``PEYTO_SERVE_REFRESH_SECONDS`` (default 60)
        and the shared registry variables.

        Raises:
            ValueError: If a required variable is missing or any value is invalid.
        """
        source = os.environ if env is None else env
        dsn = source.get("PEYTO_SERVE_DSN")
        if not dsn:
            raise ValueError("PEYTO_SERVE_DSN is not set")
        specs = _parse_specs(source.get("PEYTO_SERVE_SPECS", ""))
        max_series = _parse_number(
            "PEYTO_SERVE_MAX_SERIES", source.get("PEYTO_SERVE_MAX_SERIES", "100"), int
        )
        refresh = _parse_number(
            "PEYTO_SERVE_REFRESH_SECONDS",
            source.get("PEYTO_SERVE_REFRESH_SECONDS", "60"),
            float,
        )
        return cls.model_validate(
            {
                "dsn": dsn,
                **cls.env_values(source),
                "specs": specs,
                "preload": _parse_preload(source.get("PEYTO_SERVE_PRELOAD", ""), specs),
                "max_series": int(max_series),
                "refresh_seconds": refresh,
            }
        )
