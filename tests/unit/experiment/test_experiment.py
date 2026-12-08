"""The notebook SDK on the in-memory feature source and the filesystem registry."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from peyto.experiment import backtest_local, build_inputs, entity_frame, register
from peyto.experiment.backtest import with_params
from peyto.features import InMemoryFeatureSource
from peyto.features.errors import StaleHistory
from peyto.plugins.seasonal_naive import SeasonalNaive, SeasonalNaiveParams
from peyto.registry import FilesystemRegistry
from peyto.specs.model import ForecastSpec
from peyto.specs.store import config_hash
from peyto.testing.synthetic import default_grid, make_inputs
from peyto.timegrid import TimeGrid, last_complete, previous_periods
from peyto.worker.inputs import build_inputs as worker_build_inputs

DATASET = "target_daily"
LOADED = datetime(2026, 1, 1, tzinfo=UTC)  # long before every origin's run time
N_SERIES = 2
STEPS = 3
LAG = timedelta(hours=6)
NOW = datetime(2026, 12, 9, tzinfo=UTC)


def _spec() -> ForecastSpec:
    return ForecastSpec.model_validate(
        {
            "metadata": {"name": "nb", "owner": "o"},
            "data": {
                "series_keys": ["entity_id"],
                "target": {"feature_view": DATASET, "column": "y"},
                "features": {
                    "feast_project": "p",
                    "feature_service": "fs",
                    "history_window": 30,
                    "history": {"feature_view": "h", "column": "y"},
                },
            },
            "time": {
                "timezone": "America/Toronto",
                "grid": {"kind": "calendar", "calendar": "tsx"},
                "data_lag": "6h",
                "runs": [{"name": "daily", "on": "period", "steps": ["predict"]}],
            },
            "model": {
                "plugin": "seasonal_naive",
                "plugin_version": ">=0.1,<1",
                "params": {"season_length": 5},
            },
            "horizon": {"steps": STEPS, "gap": 0},
            "backtest": {"strategy": "expanding", "n_origins": 3, "step": 2, "metrics": ["wape"]},
            "monitoring": {"actuals": {"feature_service": "l"}},
        }
    )


@pytest.fixture
def grid() -> TimeGrid:
    return default_grid()


@pytest.fixture
def source(grid: TimeGrid) -> InMemoryFeatureSource:
    src = InMemoryFeatureSource()
    src.add(DATASET, make_inputs(grid, n_series=N_SERIES, n_periods=40).history, LOADED)
    return src


@pytest.fixture
def origin(grid: TimeGrid) -> datetime:
    return previous_periods(
        grid, last_complete(grid, datetime(2026, 12, 1, tzinfo=UTC), LAG).start, 5
    )[0].start


def test_entity_frame_has_series_by_origin_by_step_rows(
    grid: TimeGrid, source: InMemoryFeatureSource, origin: datetime
) -> None:
    frame = entity_frame(_spec(), [origin], source=source, grid=grid)
    assert len(frame) == N_SERIES * STEPS
    assert set(frame["step"]) == {1, 2, 3}
    assert (frame["origin"] == origin).all()
    assert frame["event_timestamp"].nunique() == 1


def test_as_of_defaults_to_period_end_plus_data_lag(
    grid: TimeGrid, source: InMemoryFeatureSource, origin: datetime
) -> None:
    period_end = next(p.end for p in grid.periods(origin, origin + timedelta(days=1)))
    frame = entity_frame(_spec(), [origin], source=source, grid=grid)
    assert frame["event_timestamp"].iloc[0] == period_end + LAG


def test_build_inputs_matches_worker_for_same_args(
    grid: TimeGrid, source: InMemoryFeatureSource, origin: datetime
) -> None:
    spec = _spec()
    as_of = datetime(2026, 12, 5, tzinfo=UTC)
    mine = build_inputs(spec, origin, as_of=as_of, source=source, grid=grid)
    theirs = worker_build_inputs(spec, grid, source, origin=origin, as_of=as_of, window=None)
    assert mine.history.equals(theirs.history)
    assert mine.targets == theirs.targets
    assert mine.origin == theirs.origin


def test_build_inputs_default_as_of_hides_data_loaded_later(
    grid: TimeGrid, origin: datetime
) -> None:
    src = InMemoryFeatureSource()
    history = make_inputs(grid, n_series=N_SERIES, n_periods=40).history
    src.add(DATASET, history, origin + timedelta(days=30))  # loaded long after the run
    with pytest.raises(StaleHistory):
        build_inputs(_spec(), origin, source=src, grid=grid)


def test_spec_accepts_yaml_text_and_path(
    grid: TimeGrid, source: InMemoryFeatureSource, origin: datetime, tmp_path: Path
) -> None:
    import yaml

    text = yaml.safe_dump(_spec().model_dump(mode="json", exclude_none=True))
    path = tmp_path / "spec.yaml"
    path.write_text(text)
    as_of = datetime(2026, 12, 5, tzinfo=UTC)
    from_text = build_inputs(text, origin, as_of=as_of, source=source, grid=grid)
    from_path = build_inputs(path, origin, as_of=as_of, source=source, grid=grid)
    from_file_str = build_inputs(str(path), origin, as_of=as_of, source=source, grid=grid)
    assert from_text.history.equals(from_path.history)
    assert from_text.history.equals(from_file_str.history)


def test_backtest_local_has_one_summary_row_per_h(
    grid: TimeGrid, source: InMemoryFeatureSource
) -> None:
    out = backtest_local(_spec(), source=source, as_of=NOW, grid=grid)
    assert list(out.by_h["h"]) == [1, 2, 3]
    assert {"wape", "mae", "n_cells", "skill_vs_snaive"} <= set(out.by_h.columns)
    assert out.result.cells.num_rows == int(out.by_h["n_cells"].sum())


def test_backtest_local_params_override_without_mutating_spec(
    grid: TimeGrid, source: InMemoryFeatureSource
) -> None:
    spec = _spec()
    out = backtest_local(spec, params={"season_length": 3}, source=source, as_of=NOW, grid=grid)
    assert out.spec.model.params["season_length"] == 3
    assert spec.model.params["season_length"] == 5


def test_backtest_local_matches_worker_core(grid: TimeGrid, source: InMemoryFeatureSource) -> None:
    from peyto.worker.backtest_core import run_backtest

    out = backtest_local(_spec(), SeasonalNaive, source=source, as_of=NOW, grid=grid)
    direct = run_backtest(_spec(), grid, source, SeasonalNaive, NOW)
    assert out.result.metrics == direct.metrics


@pytest.fixture
def fitted(grid: TimeGrid) -> SeasonalNaive:
    model = SeasonalNaive(SeasonalNaiveParams(season_length=5))
    model.fit(make_inputs(grid, n_series=N_SERIES, n_periods=40))
    return model


def test_register_tags_challenger_without_backtest_evidence(
    tmp_path: Path, fitted: SeasonalNaive
) -> None:
    registry = FilesystemRegistry(tmp_path / "reg")
    version = register(_spec(), fitted, registry=registry)
    got = registry.get_version("nb", version)
    assert got.tags["source"] == "notebook"
    assert got.tags["conformance"] == "passed"
    assert not got.tags.get("backtest_run_id")  # the gate reads an empty id as no evidence
    assert "backtest_state" not in got.tags
    assert got.aliases == ("challenger",)
    assert registry.resolve("nb", "champion") is None


def test_registered_version_has_no_gate_backtest_evidence(
    tmp_path: Path, fitted: SeasonalNaive
) -> None:
    from peyto.api._gate_evidence import _backtest

    registry = FilesystemRegistry(tmp_path / "reg")
    version = register(_spec(), fitted, registry=registry)
    # The gate parses backtest_run_id before touching the connection; empty yields no evidence.
    assert _backtest(None, registry.get_version("nb", version)) is None  # type: ignore[arg-type]


def test_register_twice_creates_new_versions(tmp_path: Path, fitted: SeasonalNaive) -> None:
    registry = FilesystemRegistry(tmp_path / "reg")
    assert register(_spec(), fitted, registry=registry) == 1
    assert register(_spec(), fitted, registry=registry) == 2


class _RecordingRegistry(FilesystemRegistry):
    manifests: list[Any]

    def register(self, name: str, path: str, artifact: Any, manifest: Any, tags: Any) -> int:
        self.manifests = [*getattr(self, "manifests", []), manifest]
        return super().register(name, path, artifact, manifest, tags)


def test_register_records_explicit_params_and_their_config_hash(
    tmp_path: Path, fitted: SeasonalNaive
) -> None:
    registry = _RecordingRegistry(tmp_path / "reg")
    override = {"season_length": 3}
    version = register(_spec(), fitted, registry=registry, params=override)
    assert registry.manifests[0].params["season_length"] == 3
    expected = config_hash(with_params(_spec(), override))
    assert registry.get_version("nb", version).tags["config_hash"] == expected


def test_register_defaults_to_the_params_the_model_was_built_with(
    tmp_path: Path, grid: TimeGrid
) -> None:
    model = SeasonalNaive(SeasonalNaiveParams(season_length=3))
    model.fit(make_inputs(grid, n_series=N_SERIES, n_periods=40))
    registry = _RecordingRegistry(tmp_path / "reg")
    version = register(_spec(), model, registry=registry)
    assert registry.manifests[0].params["season_length"] == 3
    expected = config_hash(with_params(_spec(), {"season_length": 3}))
    assert registry.get_version("nb", version).tags["config_hash"] == expected


def test_register_explicit_params_win_over_the_models(tmp_path: Path, grid: TimeGrid) -> None:
    model = SeasonalNaive(SeasonalNaiveParams(season_length=3))
    model.fit(make_inputs(grid, n_series=N_SERIES, n_periods=40))
    registry = _RecordingRegistry(tmp_path / "reg")
    register(_spec(), model, registry=registry, params={"season_length": 4})
    assert registry.manifests[0].params["season_length"] == 4
