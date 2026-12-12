"""Reusable contract suite for ``ModelRegistry`` adapters.

Subclass :class:`RegistryContract` in a test module and override the ``registry`` fixture::

    from contract import RegistryContract

    class TestMyAdapter(RegistryContract):
        @pytest.fixture
        def registry(self, tmp_path): return MyRegistry(...)
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from peyto.contracts import ArtifactManifest
from peyto.plugins.seasonal_naive import SeasonalNaive, SeasonalNaiveParams
from peyto.registry import (
    ModelRegistry,
    ReadOnlyRegistry,
    ReadOnlyRegistryError,
    RegistrationManifest,
    VersionNotFound,
)
from peyto.registry.deps import compute_deps_hash
from peyto.testing import make_inputs

__all__ = ["RegistryContract", "make_manifest", "save_model"]

NAME = "demo-model"
N_THREADS = 8


def save_model(directory: Path, season_length: int = 5) -> tuple[SeasonalNaive, ArtifactManifest]:
    """Save a SeasonalNaive into ``directory`` and return it with its manifest."""
    model = SeasonalNaive(SeasonalNaiveParams(season_length=season_length))
    inputs = make_inputs()
    model.fit(inputs)
    return model, model.save(str(directory))


def make_manifest(run_id: str = "run-1") -> RegistrationManifest:
    """A registration manifest matching :class:`SeasonalNaive`."""
    return RegistrationManifest(
        run_id=run_id,
        spec_name="demo",
        spec_version=3,
        spec_hash="abc123",
        plugin=SeasonalNaive.name,
        plugin_version=SeasonalNaive.version,
        feast_repo_sha="deadbeef",
        image_tag="peyto:test",
        params={"season_length": 5},
        backtest_run_id="bt-1",
    )


class RegistryContract:
    """Behaviour every registry adapter must have. Override the ``registry`` fixture."""

    @pytest.fixture
    def registry(self, tmp_path: Path) -> ModelRegistry:
        raise NotImplementedError("subclasses must provide a registry fixture")

    @pytest.fixture
    def saved(self, tmp_path: Path) -> tuple[Path, ArtifactManifest]:
        directory = tmp_path / "saved"
        _, artifact = save_model(directory)
        return directory, artifact

    @pytest.fixture
    def reg(
        self, registry: ModelRegistry, saved: tuple[Path, ArtifactManifest]
    ) -> Callable[..., int]:
        directory, artifact = saved

        def register(run_id: str = "run-1", name: str = NAME) -> int:
            return registry.register(
                name, str(directory), artifact, make_manifest(run_id), {"rmse": 1.5}
            )

        return register

    def test_register_numbers_versions_and_moves_challenger(
        self, registry: ModelRegistry, reg: Callable[..., int]
    ) -> None:
        assert reg("r1") == 1
        assert registry.resolve(NAME, "challenger") == 1
        assert reg("r2") == 2
        assert registry.resolve(NAME, "challenger") == 2
        assert registry.get_version(NAME, 1).aliases == ()
        assert registry.get_version(NAME, 2).aliases == ("challenger",)

    def test_metrics_returns_recorded_metrics_directly_and_read_only(
        self, registry: ModelRegistry, reg: Callable[..., int]
    ) -> None:
        reg()
        assert dict(registry.metrics(NAME, 1)) == {"rmse": 1.5}
        assert dict(ReadOnlyRegistry(registry).metrics(NAME, 1)) == {"rmse": 1.5}

    def test_metrics_of_unknown_version_raises(
        self, registry: ModelRegistry, reg: Callable[..., int]
    ) -> None:
        reg()
        with pytest.raises(VersionNotFound):
            registry.metrics(NAME, 9)

    def test_alias_set_resolve_delete(
        self, registry: ModelRegistry, reg: Callable[..., int]
    ) -> None:
        reg()
        reg()
        registry.set_alias(NAME, "champion", 1)
        assert registry.resolve(NAME, "champion") == 1
        registry.set_alias(NAME, "champion", 2)
        assert registry.resolve(NAME, "champion") == 2
        registry.delete_alias(NAME, "champion")
        assert registry.resolve(NAME, "champion") is None

    def test_resolve_unknown_alias_is_none(
        self, registry: ModelRegistry, reg: Callable[..., int]
    ) -> None:
        reg()
        assert registry.resolve(NAME, "nope") is None

    def test_set_alias_to_unknown_version_raises(
        self, registry: ModelRegistry, reg: Callable[..., int]
    ) -> None:
        reg()
        with pytest.raises(VersionNotFound):
            registry.set_alias(NAME, "champion", 9)

    @pytest.mark.parametrize("alias", ["Champion", "1abc", "has-dash", "", "a" * 65])
    def test_invalid_alias_rejected(
        self, registry: ModelRegistry, reg: Callable[..., int], alias: str
    ) -> None:
        reg()
        with pytest.raises(ValueError, match="alias"):
            registry.set_alias(NAME, alias, 1)

    def test_tags_persisted_from_manifest(
        self, registry: ModelRegistry, reg: Callable[..., int]
    ) -> None:
        reg("run-xyz")
        version = registry.get_version(NAME, 1)
        recorded = registry.requirements(NAME, 1)
        assert recorded
        expected = make_manifest("run-xyz").to_tags()
        assert "deps_hash" not in expected  # manifest had no requirements of its own
        expected["deps_hash"] = compute_deps_hash(recorded)
        assert dict(version.tags) == expected
        assert version.tags["gate"] == "pending"
        assert version.run_id == "run-xyz"
        assert version.tags["platform_run_id"] == "run-xyz"
        assert version.created_at.tzinfo is not None

    def test_set_tag_persisted(self, registry: ModelRegistry, reg: Callable[..., int]) -> None:
        reg()
        registry.set_tag(NAME, 1, "gate", "passed")
        registry.set_tag(NAME, 1, "note", "hello")
        tags = registry.get_version(NAME, 1).tags
        assert tags["gate"] == "passed"
        assert tags["note"] == "hello"
        assert tags["spec_hash"] == "abc123"

    def test_list_versions_ascending(
        self, registry: ModelRegistry, reg: Callable[..., int]
    ) -> None:
        for i in range(3):
            reg(f"r{i}")
        assert [v.number for v in registry.list_versions(NAME)] == [1, 2, 3]

    def test_models_are_independent(self, registry: ModelRegistry, reg: Callable[..., int]) -> None:
        reg(name="a")
        reg(name="a")
        assert reg(name="b") == 1
        assert registry.resolve("b", "challenger") == 1

    def test_load_round_trip_predicts_identical_table(
        self, registry: ModelRegistry, saved: tuple[Path, ArtifactManifest], tmp_path: Path
    ) -> None:
        directory, artifact = saved
        original = SeasonalNaive.load(str(directory), artifact)
        registry.register(NAME, str(directory), artifact, make_manifest(), {})
        loaded = registry.load(NAME, 1)
        assert loaded.name == NAME
        assert loaded.version == 1
        assert loaded.artifact.plugin == SeasonalNaive.name
        inputs = make_inputs()
        expected = original.predict(inputs, quantiles=(0.1, 0.5, 0.9)).table
        actual = loaded.forecaster.predict(inputs, quantiles=(0.1, 0.5, 0.9)).table
        assert actual.equals(expected)

    def test_unknown_name_or_version_raises(
        self, registry: ModelRegistry, reg: Callable[..., int]
    ) -> None:
        with pytest.raises(VersionNotFound):
            registry.get_version("ghost", 1)
        with pytest.raises(VersionNotFound):
            registry.list_versions("ghost")
        with pytest.raises(VersionNotFound):
            registry.load("ghost", 1)
        reg()
        with pytest.raises(VersionNotFound):
            registry.get_version(NAME, 7)
        with pytest.raises(VersionNotFound):
            registry.load(NAME, 7)

    def test_fetch_artifact_without_plugin_installed(
        self,
        registry: ModelRegistry,
        reg: Callable[..., int],
        saved: tuple[Path, ArtifactManifest],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        reg()
        monkeypatch.setattr("peyto.registry.loader.discover_plugins", lambda: {})
        fetched = registry.fetch_artifact(NAME, 1)
        _, artifact = saved
        assert fetched.manifest == artifact
        assert fetched.path.is_dir()
        assert (fetched.path / artifact.files["params"]).is_file()
        # the files restore the model for whoever has the plugin
        assert SeasonalNaive.load(str(fetched.path), fetched.manifest).params.season_length == 5

    def test_artifact_id_stable(self, registry: ModelRegistry, reg: Callable[..., int]) -> None:
        reg("r1")
        reg("r2")
        first = registry.fetch_artifact(NAME, 1)
        assert registry.fetch_artifact(NAME, 1).artifact_id == first.artifact_id
        assert first.artifact_id.startswith(f"{NAME}:1:")
        assert registry.fetch_artifact(NAME, 2).artifact_id.startswith(f"{NAME}:2:")
        assert ReadOnlyRegistry(registry).fetch_artifact(NAME, 1).artifact_id == first.artifact_id

    def test_fetch_artifact_of_unknown_version_raises(
        self, registry: ModelRegistry, reg: Callable[..., int]
    ) -> None:
        with pytest.raises(VersionNotFound):
            registry.fetch_artifact("ghost", 1)
        reg()
        with pytest.raises(VersionNotFound):
            registry.fetch_artifact(NAME, 9)

    def test_read_only_wrapper_reads_but_refuses_writes(
        self, registry: ModelRegistry, reg: Callable[..., int], saved: Any
    ) -> None:
        reg()
        ro = ReadOnlyRegistry(registry)
        assert ro.resolve(NAME, "challenger") == 1
        assert ro.get_version(NAME, 1).number == 1
        assert len(ro.list_versions(NAME)) == 1
        assert ro.load(NAME, 1).version == 1
        directory, artifact = saved
        with pytest.raises(ReadOnlyRegistryError):
            ro.register(NAME, str(directory), artifact, make_manifest(), {})
        with pytest.raises(ReadOnlyRegistryError):
            ro.set_alias(NAME, "champion", 1)
        with pytest.raises(ReadOnlyRegistryError):
            ro.delete_alias(NAME, "challenger")
        with pytest.raises(ReadOnlyRegistryError):
            ro.set_tag(NAME, 1, "k", "v")
        assert registry.resolve(NAME, "champion") is None

    def test_concurrent_registers_get_distinct_contiguous_numbers(
        self, registry: ModelRegistry, reg: Callable[..., int]
    ) -> None:
        barrier = threading.Barrier(N_THREADS)

        def worker(i: int) -> int:
            barrier.wait()
            return reg(f"r{i}")

        with ThreadPoolExecutor(max_workers=N_THREADS) as pool:
            numbers = list(pool.map(worker, range(N_THREADS)))
        assert sorted(numbers) == list(range(1, N_THREADS + 1))
        assert [v.number for v in registry.list_versions(NAME)] == sorted(numbers)

    def test_requirements_records_without_explicit_requirements(
        self, registry: ModelRegistry, reg: Callable[..., int]
    ) -> None:
        """Registration without explicit requirements still records them."""
        reg()
        requirements = registry.requirements(NAME, 1)
        assert isinstance(requirements, tuple)
        assert len(requirements) > 0
        # Should include peyto itself
        assert any(r.startswith("peyto==") for r in requirements)

    def test_requirements_of_unknown_version_raises(
        self, registry: ModelRegistry, reg: Callable[..., int]
    ) -> None:
        """requirements() raises VersionNotFound for unknown versions."""
        reg()
        with pytest.raises(VersionNotFound):
            registry.requirements("ghost", 1)
        with pytest.raises(VersionNotFound):
            registry.requirements(NAME, 99)

    def test_auto_captured_requirements_are_tagged_with_their_hash(
        self, registry: ModelRegistry, reg: Callable[..., int]
    ) -> None:
        """A registration without explicit requirements still gets a matching deps_hash tag."""
        reg()
        recorded = registry.requirements(NAME, 1)
        tags = registry.get_version(NAME, 1).tags
        assert tags["deps_hash"] == compute_deps_hash(recorded)
