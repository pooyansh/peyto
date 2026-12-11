"""Pure model operations, with no database or registry."""

from __future__ import annotations

import dataclasses
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar, Self

import pyarrow as pa
import pytest

from peyto.conformance import run_conformance
from peyto.contracts import Capabilities, ForecastInputs, ForecastOutput
from peyto.plugins.ar_recursive import ARRecursive
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.registry.port import FetchedArtifact, artifact_id_for
from peyto.runner import ops
from peyto.runner.contract import Fold, RunRequest
from peyto.runner.ops import OpError, RunOutcome, Workspace, execute
from peyto.runner.tables import fold_fingerprint, slice_fold
from peyto.testing import make_inputs
from peyto.worker.inputs import _slice_history

PLUGINS: dict[str, Any] = {"seasonal_naive": SeasonalNaive, "ar_recursive": ARRecursive}
QUANTILES = (0.1, 0.5, 0.9)


def _request(inputs: ForecastInputs, op: str = "fit", **overrides: Any) -> RunRequest:
    fields: dict[str, Any] = {
        "op": op,
        "role": "predict" if op == "predict" else "train",
        "run_key": "k" * 32,
        "model_identity": "inproc:seasonal_naive",
        "plugin": "seasonal_naive",
        "plugin_version": SeasonalNaive.version,
        "params": {"season_length": 5},
        "seed": 3,
        "quantiles": QUANTILES,
        "origin": inputs.origin,
        "targets": inputs.targets,
        "steps_ahead": inputs.steps_ahead,
        "tz": inputs.tz,
    }
    fields.update(overrides)
    return RunRequest(**fields)


def _folds(inputs: ForecastInputs, n: int = 3) -> tuple[Fold, ...]:
    ds = sorted(set(inputs.history["ds"].to_pylist()))
    origins = ds[-n - 2 : -2]
    return tuple(
        Fold(o, tuple(ds[ds.index(o) + 1 : ds.index(o) + 3]), (1, 2), None) for o in origins
    )


def _fit(inputs: ForecastInputs, out: Path, **overrides: Any) -> RunOutcome:
    ws = Workspace(_request(inputs, **overrides), inputs.history, out_dir=out)
    return execute(ws, plugins=PLUGINS)


def test_fit_saves_artifact_and_manifest(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=2, n_periods=30)
    outcome = _fit(inputs, tmp_path)
    assert outcome.artifact_dir == tmp_path / "artifact"
    assert outcome.artifact is not None
    assert (outcome.artifact.plugin, outcome.artifact.plugin_version) == (
        "seasonal_naive",
        SeasonalNaive.version,
    )
    assert all((outcome.artifact_dir / name).exists() for name in outcome.artifact.files.values())
    assert outcome.requirements is not None and any(
        r.startswith("pyarrow==") for r in outcome.requirements
    )


def test_fit_can_leave_the_environment_uncaptured(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=1, n_periods=20)
    ws = Workspace(_request(inputs), inputs.history, out_dir=tmp_path)
    assert execute(ws, plugins=PLUGINS, capture_env=False).requirements is None


def test_predict_loads_artifact_and_returns_forecast(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=2, n_periods=30)
    fitted = _fit(inputs, tmp_path)
    assert fitted.artifact is not None and fitted.artifact_dir is not None
    artifact = FetchedArtifact(
        fitted.artifact_dir, fitted.artifact, artifact_id_for("m", 1, fitted.artifact)
    )
    ws = Workspace(_request(inputs, "predict"), inputs.history, artifact=artifact)
    forecast = execute(ws, plugins=PLUGINS).forecast
    expected = SeasonalNaive(SeasonalNaive.params_schema(season_length=5)).predict(
        inputs, quantiles=QUANTILES
    )
    assert forecast is not None and forecast.table.equals(expected.table)


def test_predict_uses_loaded_forecaster_when_given(monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = make_inputs(n_series=2, n_periods=30)

    def no_load(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("must not load")

    monkeypatch.setattr(SeasonalNaive, "load", no_load)
    model = SeasonalNaive(SeasonalNaive.params_schema(season_length=5))
    ws = Workspace(_request(inputs, "predict"), inputs.history, loaded=model)
    assert execute(ws, plugins=PLUGINS).forecast is not None


def test_fit_incremental_continues_the_loaded_parent(tmp_path: Path) -> None:
    calls: list[dict[str, float]] = []

    class Incremental(SeasonalNaive):
        def fit_incremental(
            self, inputs: Any, *, budget: dict[str, float], seed: int | None
        ) -> Self:
            calls.append(dict(budget))
            return self

    inputs = make_inputs(n_series=1, n_periods=20)
    parent = Incremental(Incremental.params_schema(season_length=5))
    request = _request(inputs, "fit_incremental", budget={"epochs": 2.0})
    ws = Workspace(request, inputs.history, loaded=parent, out_dir=tmp_path)
    outcome = execute(ws, plugins={"seasonal_naive": Incremental})
    assert calls == [{"epochs": 2.0}]
    assert outcome.artifact is not None


def test_folds_slices_like_worker_inputs() -> None:
    inputs = make_inputs(n_series=2, n_periods=40)
    folds = _folds(inputs)
    ws = Workspace(_request(inputs, "folds", folds=folds), inputs.history)
    outcome = execute(ws, plugins=PLUGINS)
    for key, fold in zip(outcome.fold_order, folds, strict=True):
        sliced = _slice_history(inputs.history, fold.history_start, fold.origin, None)
        fold_inputs = ForecastInputs(sliced, fold.origin, fold.targets, fold.steps_ahead, inputs.tz)
        model = SeasonalNaive(SeasonalNaive.params_schema(season_length=5))
        assert outcome.folds[key].equals(model.predict(fold_inputs, quantiles=QUANTILES).table)


def test_folds_skip_by_fingerprint_and_on_fold_order() -> None:
    inputs = make_inputs(n_series=2, n_periods=40)
    folds = _folds(inputs)
    request = _request(inputs, "folds", folds=folds)
    ws = Workspace(request, inputs.history)
    keys = [fold_fingerprint(slice_fold(ws.history, f), f, request) for f in folds]
    assert tuple(keys) == ops.fold_fingerprints(ws)
    seen: list[str] = []
    outcome = execute(
        ws,
        plugins=PLUGINS,
        skip=frozenset({keys[1]}),
        on_fold=lambda key, table: seen.append(key),
    )
    assert seen == [keys[0], keys[2]]
    assert outcome.fold_order == tuple(keys)
    assert outcome.folds_reused == (keys[1],)
    assert list(outcome.folds) == [keys[0], keys[2]]


def test_folds_calls_check_between_folds() -> None:
    inputs = make_inputs(n_series=1, n_periods=40)
    ws = Workspace(_request(inputs, "folds", folds=_folds(inputs, 3)), inputs.history)
    calls: list[int] = []
    execute(ws, plugins=PLUGINS, check=lambda: calls.append(1))
    assert len(calls) == 3


def test_folds_without_fingerprints_use_positional_keys() -> None:
    inputs = make_inputs(n_series=1, n_periods=40)
    ws = Workspace(_request(inputs, "folds", folds=_folds(inputs, 2)), inputs.history)
    assert execute(ws, plugins=PLUGINS, fingerprints=False).fold_order == ("fold-0", "fold-1")


def test_plugin_version_mismatch_category_plugin(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=1, n_periods=20)
    with pytest.raises(OpError) as caught:
        _fit(inputs, tmp_path, plugin_version="9.9.9")
    assert caught.value.category == "plugin"


def test_missing_plugin_category_plugin(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=1, n_periods=20)
    with pytest.raises(OpError) as caught:
        _fit(inputs, tmp_path, plugin="nope")
    assert caught.value.category == "plugin"


def test_input_error_category_input(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=1, n_periods=20)
    early = datetime(2026, 1, 5, tzinfo=inputs.origin.tzinfo)
    with pytest.raises(OpError) as caught:
        _fit(inputs, tmp_path, origin=early, targets=(datetime(2026, 1, 6, tzinfo=early.tzinfo),))
    assert caught.value.category == "input"


def test_bad_params_category_input(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=1, n_periods=20)
    with pytest.raises(OpError) as caught:
        _fit(inputs, tmp_path, params={"season_length": -1})
    assert caught.value.category == "input"


def test_model_error_category_model(tmp_path: Path) -> None:
    class Broken(SeasonalNaive):
        capabilities: ClassVar[Capabilities] = dataclasses.replace(
            SeasonalNaive.capabilities, requires_fit=True
        )

        def fit(self, inputs: ForecastInputs, *, seed: int | None = None) -> Self:
            raise RuntimeError("boom")

    inputs = make_inputs(n_series=1, n_periods=20)
    ws = Workspace(_request(inputs), inputs.history, out_dir=tmp_path)
    with pytest.raises(OpError) as caught:
        execute(ws, plugins={"seasonal_naive": Broken})
    assert caught.value.category == "model"
    assert isinstance(caught.value.exc, RuntimeError)


def test_wrong_output_type_category_output() -> None:
    class Wrong(SeasonalNaive):
        def predict(self, inputs: ForecastInputs, *, quantiles: Any = (0.5,)) -> ForecastOutput:
            return pa.table({"x": [1]})  # type: ignore[return-value]

    inputs = make_inputs(n_series=1, n_periods=20)
    model = Wrong(Wrong.params_schema(season_length=5))
    ws = Workspace(_request(inputs, "predict"), inputs.history, loaded=model)
    with pytest.raises(OpError) as caught:
        execute(ws, plugins={"seasonal_naive": Wrong})
    assert caught.value.category == "output"


def test_describe_includes_retrain_strategies() -> None:
    class Incremental(SeasonalNaive):
        retrain_strategies: ClassVar[tuple[str, ...]] = ("full", "incremental")

        def fit_incremental(self, inputs: Any, *, budget: Any, seed: Any) -> Self:
            return self

    info = ops.describe("seasonal_naive", {"seasonal_naive": Incremental})
    assert info["retrain_strategies"] == ["full", "incremental"]
    assert info["incremental"] is True
    assert info["version"] == SeasonalNaive.version
    assert info["capabilities"]["requires_fit"] is SeasonalNaive.capabilities.requires_fit
    assert "season_length" in info["params_schema"]["properties"]
    assert ops.describe("seasonal_naive", PLUGINS)["incremental"] is False


def test_describe_unknown_plugin_raises() -> None:
    with pytest.raises(LookupError):
        ops.describe("nope", PLUGINS)


def test_conformance_matches_run_conformance() -> None:
    report = run_conformance(SeasonalNaive)
    answer = ops.conformance(SeasonalNaive)
    assert answer["ok"] is report.ok
    assert answer["passed"] == list(report.passed)
    assert answer["failed"] == dict(report.failed)
