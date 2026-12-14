"""DbChampionRegistry: the audit trail decides the champion, the registry alias only warns."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from peyto.promotion.champion import DbChampionRegistry
from peyto.registry import ReadOnlyRegistry
from peyto.registry.port import ReadOnlyRegistryError


class _Inner:
    def __init__(self, aliases: dict[str, int | None]) -> None:
        self.aliases = aliases
        self.writes: list[tuple[str, str, int]] = []

    def resolve(self, name: str, alias: str) -> int | None:
        value = self.aliases.get(alias)
        if value == -1:
            raise RuntimeError("mlflow down")
        return value

    def set_alias(self, name: str, alias: str, version: int) -> None:
        self.writes.append((name, alias, version))

    def get_version(self, name: str, version: int) -> str:
        return f"{name}:{version}"


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _wrap(inner: _Inner, champion: int | None, clock: _Clock | None = None) -> DbChampionRegistry:
    return DbChampionRegistry(
        inner,  # type: ignore[arg-type]
        lambda name: champion,
        **({"clock": clock} if clock else {}),
    )


def test_champion_comes_from_db_even_when_alias_was_moved(
    caplog: pytest.LogCaptureFixture,
) -> None:
    registry = _wrap(_Inner({"champion": 9}), 2)
    with caplog.at_level(logging.WARNING):
        assert registry.resolve("m", "champion") == 2
        assert registry.resolve("m", "champion") == 2
    warnings = [r for r in caplog.records if "promotion audit" in r.getMessage()]
    assert len(warnings) == 1  # once per distinct disagreement


def test_no_db_row_means_no_champion_even_if_alias_exists() -> None:
    assert _wrap(_Inner({"champion": 3}), None).resolve("m", "champion") is None


def test_agreeing_alias_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert _wrap(_Inner({"champion": 2}), 2).resolve("m", "champion") == 2
    assert not caplog.records


def test_registry_outage_does_not_block_db_champion() -> None:
    assert _wrap(_Inner({"champion": -1}), 4).resolve("m", "champion") == 4


def test_other_aliases_and_calls_go_to_the_registry() -> None:
    inner = _Inner({"previous_champion": 1})
    registry = _wrap(inner, 2)
    assert registry.resolve("m", "previous_champion") == 1
    assert registry.get_version("m", 5) == "m:5"
    registry.set_alias("m", "challenger", 4)
    assert inner.writes == [("m", "challenger", 4)]


def test_read_only_wrapper_still_refuses_writes() -> None:
    registry: Any = ReadOnlyRegistry(_wrap(_Inner({}), 1))
    assert registry.resolve("m", "champion") == 1
    with pytest.raises(ReadOnlyRegistryError):
        registry.set_alias("m", "champion", 2)


def test_alias_is_compared_at_most_once_per_interval(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = _Clock()
    inner = _Inner({"champion": 9})
    registry = _wrap(inner, 2, clock)
    reads: list[int] = []
    original = inner.resolve
    inner.resolve = lambda n, a: (reads.append(1), original(n, a))[1]  # type: ignore[method-assign]
    for _ in range(5):
        registry.resolve("m", "champion")
    assert len(reads) == 1
    clock.now = 61.0
    registry.resolve("m", "champion")
    assert len(reads) == 2


def test_unreadable_alias_warns_once_per_outage(caplog: pytest.LogCaptureFixture) -> None:
    clock = _Clock()
    registry = _wrap(_Inner({"champion": -1}), 4, clock)
    with caplog.at_level(logging.WARNING):
        for tick in (0.0, 100.0, 200.0):
            clock.now = tick
            assert registry.resolve("m", "champion") == 4
    assert len([r for r in caplog.records if "cannot read" in r.getMessage()]) == 1


def test_mirror_champion_is_the_raw_alias() -> None:
    assert _wrap(_Inner({"champion": 9}), 2).mirror_champion("m") == 9
