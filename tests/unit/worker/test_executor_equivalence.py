"""The in-process and subprocess executors give identical results through ``modelops``.

Fit then predict, and a five-fold walk, for a plugin that needs no fit (``seasonal_naive``) and
one that does (``ar_recursive``). The tables must be equal and the artifact manifests equal; a
difference is fixed in the serialisation, never by a tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import UUID

import pyarrow as pa
import pytest

from peyto.contracts import ArtifactManifest, ForecastInputs, ForecastOutput
from peyto.executor import executor_for
from peyto.jobqueue.client import Job, Lease
from peyto.plugins.ar_recursive import ARRecursive
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.registry.port import FetchedArtifact, artifact_id_for
from peyto.runner.contract import Fold
from peyto.testing import make_inputs
from peyto.worker import modelops
from peyto.worker.context import WorkerContext
from peyto.worker.modelops import ModelRef

QUANTILES = (0.1, 0.5, 0.9)
SEED = 11
N_FOLDS = 5
PLUGINS: dict[str, Any] = {
    "seasonal_naive": (SeasonalNaive, {"season_length": 5}),
    "ar_recursive": (ARRecursive, {}),
}


@dataclass(frozen=True)
class Scenario:
    """What one executor produced for one plugin."""

    manifest: ArtifactManifest
    forecast: ForecastOutput
    folds: list[pa.Table]


class _Queue:
    def __init__(self, conn: Any) -> None:
        pass

    def record_manifest(self, *args: Any, **kwargs: Any) -> bool:
        return True


@pytest.fixture(autouse=True)
def _no_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(modelops, "QueueClient", _Queue)
    modelops._ATTEMPT.set(None)


def _lease() -> Lease:
    job = Job(
        id=UUID("00000000-0000-0000-0000-0000000000cc"),
        queue="experiment",
        kind="backtest",
        spec_name="s",
        origin=None,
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
        spec_version=None,
        submitted_by=None,
    )
    return Lease(job, "w1", 1, datetime(2026, 12, 11, tzinfo=UTC))


def _folds(inputs: ForecastInputs) -> tuple[Fold, ...]:
    ds = sorted(set(inputs.history["ds"].to_pylist()))
    origins = ds[-N_FOLDS - 3 : -3]
    return tuple(
        Fold(o, tuple(ds[ds.index(o) + 1 : ds.index(o) + 3]), (1, 2), ds[ds.index(o) - 25])
        for o in origins
    )


def _scenario(kind: str, plugin: str, root: Path) -> Scenario:
    cls, params = PLUGINS[plugin]
    inputs = make_inputs(n_series=3, n_periods=60, horizon=3)
    ctx = WorkerContext(
        connect=MagicMock(),
        features=MagicMock(),
        registry=MagicMock(),
        image_tag=None,
        workdir=root / "work",
        worker_id="w1",
        executor=executor_for(kind),
    )
    lease, keeper, conn = _lease(), MagicMock(), MagicMock()
    ref = ModelRef(cls.name, cls.version, params, cls=cls)

    fitted = modelops.fit(ctx, conn, lease, keeper, ref, inputs, seed=SEED)
    restored = cls.load(str(fitted.artifact_dir), fitted.manifest)
    fetched = FetchedArtifact(
        fitted.artifact_dir, fitted.manifest, artifact_id_for("m", 1, fitted.manifest)
    )
    served = ModelRef(
        cls.name, cls.version, fitted.manifest.params, artifact=fetched, loaded=restored, cls=cls
    )
    forecast = modelops.predict(ctx, conn, lease, keeper, served, inputs, quantiles=QUANTILES)

    walk = _folds(inputs)
    tables = modelops.folds(
        ctx, conn, lease, keeper, ref, inputs.history, walk,
        seed=SEED, quantiles=QUANTILES, role="candidate", tz=inputs.tz,
    )  # fmt: skip
    return Scenario(fitted.manifest, forecast, tables)


@pytest.fixture
def baseline(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Scenario:
    return _scenario(
        "inprocess", request.node.callspec.params["plugin"], tmp_path_factory.mktemp("b")
    )


@pytest.mark.parametrize("plugin", sorted(PLUGINS))
@pytest.mark.parametrize("kind", ["inprocess", "subprocess"])
def test_executors_give_identical_results(
    kind: str, plugin: str, baseline: Scenario, tmp_path: Path
) -> None:
    got = _scenario(kind, plugin, tmp_path)
    assert got.manifest == baseline.manifest
    assert got.forecast.quantiles == baseline.forecast.quantiles
    assert got.forecast.table.equals(baseline.forecast.table)
    assert len(got.folds) == N_FOLDS == len(baseline.folds)
    for fold, expected in zip(got.folds, baseline.folds, strict=True):
        assert fold.equals(expected)


@pytest.mark.parametrize("plugin", sorted(PLUGINS))
def test_in_process_matches_direct_plugin_calls(plugin: str, tmp_path: Path) -> None:
    """The baseline itself is what calling the plugin directly gives."""
    cls, params = PLUGINS[plugin]
    inputs = make_inputs(n_series=3, n_periods=60, horizon=3)
    direct = cls(cls.params_schema.model_validate(params))
    direct = direct.fit(inputs, seed=SEED) if cls.capabilities.requires_fit else direct
    expected = direct.predict(inputs, quantiles=QUANTILES).table
    got = _scenario("inprocess", plugin, tmp_path)
    assert got.forecast.table.equals(expected)
    assert got.manifest == direct.save(str(tmp_path / "direct"))
