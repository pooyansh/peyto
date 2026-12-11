"""The in-process executor runs synchronously and writes nothing."""

from __future__ import annotations

from pathlib import Path

import pytest
from fakes import make_request
from pydantic import ValidationError

from peyto.executor.inprocess import InProcessExecutor
from peyto.executor.port import ImageRef, ImageUnavailable, PreparedRun
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.runner.ops import Workspace
from peyto.testing import make_inputs

PLUGINS = {"seasonal_naive": SeasonalNaive}


def _run(tmp_path: Path, **overrides: object) -> PreparedRun:
    inputs = make_inputs(n_series=2, n_periods=30)
    request = make_request(inputs, "predict", **overrides)
    model = SeasonalNaive(SeasonalNaive.params_schema(season_length=5))
    workspace = Workspace(request, inputs.history, loaded=model)
    return PreparedRun(request, "l" * 16, tmp_path / "never", workspace=workspace, plugins=PLUGINS)


def test_start_runs_synchronously_and_exited(tmp_path: Path) -> None:
    executor = InProcessExecutor()
    handle = executor.start(_run(tmp_path))
    assert executor.status(handle).state == "exited"
    assert executor.result(handle).forecast is not None


def test_result_in_memory_no_files(tmp_path: Path) -> None:
    executor = InProcessExecutor()
    executor.start(_run(tmp_path))
    assert not (tmp_path / "never").exists()
    assert list(tmp_path.iterdir()) == []


def test_errors_surface_as_the_plugins_own_exception(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=1, n_periods=20)
    request = make_request(inputs, "fit", params={"season_length": -1})
    workspace = Workspace(request, inputs.history, out_dir=tmp_path)
    run = PreparedRun(request, "l" * 16, tmp_path / "never", workspace=workspace, plugins=PLUGINS)
    with pytest.raises(ValidationError):
        InProcessExecutor().start(run)


def test_cleanup_forgets_the_outcome(tmp_path: Path) -> None:
    executor = InProcessExecutor()
    handle = executor.start(_run(tmp_path))
    executor.cleanup(handle)
    assert executor.status(handle).state == "gone"


def test_detachable_false() -> None:
    assert InProcessExecutor.detachable is False and InProcessExecutor.file_based is False


def test_image_placement_is_refused() -> None:
    ref = ImageRef.parse(f"localhost:5000/x/y@sha256:{'ab' * 32}")
    with pytest.raises(ImageUnavailable, match="no container executor"):
        InProcessExecutor().check_image(ref)
