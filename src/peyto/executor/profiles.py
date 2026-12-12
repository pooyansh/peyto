"""Resource profiles: the named limits a spec's ``model.compute`` picks from.

A deployment defines them (``models.profiles`` in the deployment file) and renders them as the
``PEYTO_EXECUTOR_PROFILES`` JSON the api, workers and launcher read. The profile ``default``
always exists.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from peyto.executor.port import DEFAULT_PROFILE, ResourceProfile

__all__ = ["DEFAULT_NAME", "ENV_VAR", "parse", "profiles_from_env"]

ENV_VAR = "PEYTO_EXECUTOR_PROFILES"
DEFAULT_NAME = DEFAULT_PROFILE.name
_FIELDS = frozenset({"cpu", "memory_mib", "gpu", "wall_seconds", "disk_gib", "isolated"})


def _profile(name: str, body: Any) -> ResourceProfile:
    if not isinstance(body, dict):
        raise ValueError(f"profile {name!r} must be an object")
    unknown = sorted(set(body) - _FIELDS)
    if unknown:
        raise ValueError(f"profile {name!r} has unknown keys {unknown}")
    base = {key: getattr(DEFAULT_PROFILE, key) for key in _FIELDS}
    return ResourceProfile(name=name, **{**base, **body})


def parse(text: str | None) -> dict[str, ResourceProfile]:
    """Profiles by name from the ``PEYTO_EXECUTOR_PROFILES`` JSON; ``default`` is always there.

    Keys a profile leaves out take the default profile's values. A profile with ``gpu > 0`` is
    isolated.

    Raises:
        ValueError: If the text is not a JSON object of profile objects, or a limit is invalid.
    """
    if not text or not text.strip():
        return {DEFAULT_NAME: DEFAULT_PROFILE}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{ENV_VAR} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{ENV_VAR} must be a JSON object of profiles")
    profiles = {str(name): _profile(str(name), body) for name, body in data.items()}
    profiles.setdefault(DEFAULT_NAME, DEFAULT_PROFILE)
    return profiles


def profiles_from_env(env: Mapping[str, str]) -> dict[str, ResourceProfile]:
    """:func:`parse` of ``PEYTO_EXECUTOR_PROFILES`` in ``env``."""
    return parse(env.get(ENV_VAR))
