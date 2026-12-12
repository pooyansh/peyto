"""``handle_train`` fits through ``modelops`` and registers the artifact it returns."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import MagicMock
from uuid import UUID

import pytest

from peyto.executor.port import Detached, ExecutorUnavailable, ImageUnavailable
from peyto.executor.subprocess import SubprocessExecutor
from peyto.jobqueue.client import Job, Lease, LeaseLost
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.registry.port import RegistrationManifest
from peyto.retrain import StrategyChoice
from peyto.specs.model import ForecastSpec
from peyto.testing import default_grid, make_inputs
from peyto.worker import modelops
from peyto.worker.context import WorkerContext
from peyto.worker.handlers import train

ORIGIN = datetime(2026, 12, 8, tzinfo=UTC)


def _spec() -> ForecastSpec:
    return ForecastSpec.model_validate(
        {
            "metadata": {"name": "t", "owner": "o"},
            "data": {
                "series_keys": ["entity_id"],
                "target": {"feature_view": "target_daily", "column": "y"},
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
                "seed": 4,
            },
            "horizon": {"steps": 3, "gap": 0},
            "backtest": {"strategy": "expanding", "n_origins": 3, "step": 2, "metrics": ["wape"]},
            "monitoring": {"actuals": {"feature_service": "l"}},
        }
    )


def _lease() -> Lease:
    job = Job(
        id=UUID("00000000-0000-0000-0000-0000000000bb"),
        queue="experiment",
        kind="train",
        spec_name="t",
        origin=ORIGIN,
        as_of=None,
        attempts=1,
        state="RUNNING",
        worker_id="w1",
        payload={},
        depends_on=(),
        purpose="official",
        model_version=None,
        pin_as_of=False,
        not_before=None,
        spec_version=1,
        submitted_by=None,
    )
    return Lease(job, "w1", 1, datetime(2026, 12, 11, tzinfo=UTC))


class FakeQueue:
    finished: ClassVar[list[tuple[str, str | None]]] = []
    manifests: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, conn: Any) -> None:
        pass

    def record_manifest(self, lease: Lease, manifest: dict[str, Any], **_: Any) -> bool:
        type(self).manifests.append(manifest)
        return True

    def finish(self, lease: Lease, state: str, error: str | None = None, **_: Any) -> bool:
        type(self).finished.append((state, error))
        return True


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    FakeQueue.finished, FakeQueue.manifests = [], []
    seen: dict[str, Any] = {"fits": []}
    real_fit = modelops.fit

    def spy_fit(*args: Any, **kwargs: Any) -> modelops.FitResult:
        result = real_fit(*args, **kwargs)
        seen["fits"].append(result)
        return result

    def register(name: str, model_dir: str, artifact: Any, manifest: Any, metrics: Any) -> int:
        seen["register"] = (name, model_dir, artifact, manifest, metrics)
        seen["dir_existed"] = Path(model_dir).is_dir()
        return 7

    registry = MagicMock()
    registry.resolve.return_value = None
    registry.register.side_effect = register
    seen["registry"] = registry
    inputs = make_inputs(n_series=2, n_periods=40)
    monkeypatch.setattr(train, "QueueClient", FakeQueue)
    monkeypatch.setattr(train, "load_job_spec", lambda *a, **k: (_spec(), default_grid(), 1))
    monkeypatch.setattr(train, "_training_inputs", lambda *a, **k: inputs)
    monkeypatch.setattr(train, "_find_evidence", lambda *a, **k: None)
    monkeypatch.setattr(train, "_run_id", lambda *a, **k: "run-1")
    monkeypatch.setattr(train, "_conformance_passed", lambda cls: True)
    monkeypatch.setattr(modelops, "fit", spy_fit)
    monkeypatch.setattr(modelops, "QueueClient", FakeQueue)
    seen["tmp"] = tmp_path
    return seen


def _ctx(tmp_path: Path, registry: Any, executor: Any = None) -> WorkerContext:
    kwargs: dict[str, Any] = {} if executor is None else {"executor": executor}
    return WorkerContext(
        connect=MagicMock(),
        features=MagicMock(),
        registry=registry,
        image_tag="img:1",
        workdir=tmp_path / "work",
        worker_id="w1",
        **kwargs,
    )


def test_train_uses_modelops_and_registers_its_artifact(harness: dict[str, Any]) -> None:
    ctx = _ctx(harness["tmp"], harness["registry"])
    train.handle_train(ctx, MagicMock(), _lease(), MagicMock())
    (fitted,) = harness["fits"]
    name, model_dir, artifact, manifest, _ = harness["register"]
    assert (name, model_dir) == ("t", str(fitted.artifact_dir))
    assert artifact is fitted.manifest
    assert isinstance(manifest, RegistrationManifest)
    assert manifest.requirements == ()  # in-process: the registry captures its own environment
    assert FakeQueue.finished == [("SUCCEEDED", None)]
    assert harness["registry"].set_tag.call_count >= 5
    assert FakeQueue.manifests[-1]["train"]["model_version"] == 7


def test_train_registers_the_environment_a_file_based_fit_recorded(
    harness: dict[str, Any],
) -> None:
    ctx = _ctx(harness["tmp"], harness["registry"], SubprocessExecutor())
    train.handle_train(ctx, MagicMock(), _lease(), MagicMock())
    _, model_dir, _, manifest, _ = harness["register"]
    assert harness["dir_existed"] is True
    assert any(r.startswith("pyarrow==") for r in manifest.requirements)
    assert not Path(model_dir).exists()  # the run's files are released after registering
    assert FakeQueue.finished == [("SUCCEEDED", None)]


@pytest.mark.parametrize(
    "error", [LeaseLost("x"), Detached("x"), ExecutorUnavailable("x"), ImageUnavailable("x")]
)
def test_incremental_job_level_errors_do_not_fall_back_to_full(
    harness: dict[str, Any], monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(train, "_fit_incremental", boom)
    ctx = _ctx(harness["tmp"], harness["registry"])
    choice = StrategyChoice("incremental", 1, None)
    inputs = make_inputs(n_series=1, n_periods=20)
    with pytest.raises(type(error)):
        train._fit(
            ctx, MagicMock(), _lease(), MagicMock(), _spec(), SeasonalNaive, inputs, choice, {}
        )
    assert harness["fits"] == []


def test_incremental_plugin_failure_still_falls_back_to_full(
    harness: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("diverged")

    monkeypatch.setattr(train, "_fit_incremental", boom)
    ctx = _ctx(harness["tmp"], harness["registry"])
    inputs = make_inputs(n_series=1, n_periods=20)
    _fitted, choice = train._fit(
        ctx, MagicMock(), _lease(), MagicMock(), _spec(), SeasonalNaive,
        inputs, StrategyChoice("incremental", 1, None), {},
    )  # fmt: skip
    assert (
        choice.strategy == "full" and choice.fallback_reason == "incremental_failed: RuntimeError"
    )
    assert len(harness["fits"]) == 1
