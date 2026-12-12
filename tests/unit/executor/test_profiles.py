"""Resource profiles from PEYTO_EXECUTOR_PROFILES."""

from __future__ import annotations

import json

import pytest

from peyto.executor import container_backend
from peyto.executor.port import DEFAULT_PROFILE
from peyto.executor.profiles import parse, profiles_from_env


@pytest.mark.parametrize("text", [None, "", "  ", "{}"])
def test_empty_means_only_the_default_profile(text: str | None) -> None:
    assert parse(text) == {"default": DEFAULT_PROFILE}


def test_profiles_inherit_the_default_limits() -> None:
    profiles = parse(json.dumps({"big": {"cpu": 4, "memory_mib": 16384}}))
    assert set(profiles) == {"default", "big"}
    big = profiles["big"]
    assert (big.cpu, big.memory_mib, big.wall_seconds, big.isolated) == (
        4,
        16384,
        DEFAULT_PROFILE.wall_seconds,
        False,
    )


def test_gpu_profile_is_isolated() -> None:
    assert parse(json.dumps({"gpu1": {"gpu": 1}}))["gpu1"].isolated is True


def test_a_declared_default_replaces_the_builtin() -> None:
    assert parse('{"default": {"cpu": 2}}')["default"].cpu == 2


@pytest.mark.parametrize(
    "text", ["[", "[]", '{"a": 1}', '{"a": {"cpus": 2}}', '{"a": {"cpu": 0}}', '{"a": {"gpu": -1}}']
)
def test_invalid_profiles_are_refused(text: str) -> None:
    with pytest.raises(ValueError):
        parse(text)


def test_from_env_reads_the_variable() -> None:
    assert "x" in profiles_from_env({"PEYTO_EXECUTOR_PROFILES": '{"x": {}}'})


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, False), ("inprocess", False), ("subprocess", False), ("docker", True), ("ecs", True)],
)
def test_container_backend_from_env(value: str | None, expected: bool) -> None:
    env = {} if value is None else {"PEYTO_EXECUTOR_BACKEND": value}
    assert container_backend(env) is expected
