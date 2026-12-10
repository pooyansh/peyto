"""Handlers apply the dependency policy when they load a registered version."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from contract import make_manifest, save_model

from peyto.contracts import ForecastOutput
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.registry import ALIAS_CHAMPION, DepsPolicy, FilesystemRegistry, depcheck
from peyto.testing import make_inputs
from peyto.worker.context import WorkerContext
from peyto.worker.handlers.backtest import _load_champion
from peyto.worker.handlers.predict import _forecast

DRIFTED = ("numpy==0.0.1",)
PLUGINS = {"seasonal_naive": SeasonalNaive}


@pytest.fixture(autouse=True)
def _clear_warned() -> None:
    depcheck._WARNED.clear()


def _spec() -> Any:
    return SimpleNamespace(
        metadata=SimpleNamespace(name="demo"),
        horizon=SimpleNamespace(steps=5, gap=0),
        model=SimpleNamespace(quantiles=(0.1, 0.5, 0.9)),
    )


def _ctx(tmp_path: Path, policy: DepsPolicy) -> WorkerContext:
    registry = FilesystemRegistry(tmp_path / "reg")
    _, artifact = save_model(tmp_path / "m")
    manifest = dataclasses.replace(make_manifest(), requirements=DRIFTED)
    version = registry.register("demo", str(tmp_path / "m"), artifact, manifest, {})
    registry.set_alias("demo", ALIAS_CHAMPION, version)
    return WorkerContext(
        connect=lambda: None,  # type: ignore[arg-type, return-value]
        features=None,  # type: ignore[arg-type]
        registry=registry,
        image_tag=None,
        workdir=tmp_path,
        worker_id="w",
        deps_policy=policy,
    )


def test_predict_under_refuse_returns_the_mismatch_message(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, "refuse")
    result = _forecast(ctx, _spec(), make_inputs(), 1, PLUGINS)
    assert isinstance(result, str)
    assert "numpy 0.0.1→" in result


def test_predict_under_warn_succeeds_and_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    ctx = _ctx(tmp_path, "warn")
    with caplog.at_level(logging.WARNING):
        result = _forecast(ctx, _spec(), make_inputs(), 1, PLUGINS)
    assert isinstance(result, ForecastOutput)
    assert any("numpy 0.0.1→" in r.getMessage() for r in caplog.records)


def test_predict_under_off_succeeds_silently(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    ctx = _ctx(tmp_path, "off")
    with caplog.at_level(logging.WARNING):
        assert isinstance(_forecast(ctx, _spec(), make_inputs(), 1, PLUGINS), ForecastOutput)
    assert not caplog.records


def test_backtest_skips_a_champion_whose_dependencies_drifted(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, "refuse")
    champion, reason = _load_champion(ctx, "demo", PLUGINS)
    assert champion is None
    assert reason is not None and "numpy 0.0.1→" in reason
