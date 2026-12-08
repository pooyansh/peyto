"""Local backtests for notebooks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from peyto.contracts import Forecaster
from peyto.experiment._spec import SpecLike, resolve_grid, resolve_spec
from peyto.features import FeatureSource
from peyto.features.factory import build_feature_source
from peyto.metrics import summarize
from peyto.plugins.discovery import discover_plugins
from peyto.specs.model import ForecastSpec
from peyto.timegrid import TimeGrid
from peyto.worker.backtest_core import BENCHMARK_PLUGIN, BacktestResult, run_backtest
from peyto.worker.specs import plugin_class

__all__ = ["LocalBacktest", "backtest_local", "summary_by_h", "with_params"]

BY_H_COLUMNS = ["h", "n_cells", "wape", "mae", "skill_vs_snaive"]


@dataclass(frozen=True)
class LocalBacktest:
    """A local backtest: the worker's result and its per-horizon summary.

    Attributes:
        result: The worker's :class:`BacktestResult` (cells, benchmark cells, metrics).
        by_h: One row per step ahead ``h`` with ``n_cells``, ``wape``, ``mae`` and
            ``skill_vs_snaive`` (benchmark-relative, on the shared cells).
        spec: The spec that was run (with any params override applied).
    """

    result: BacktestResult
    by_h: pd.DataFrame
    spec: ForecastSpec


def with_params(spec: ForecastSpec, params: Mapping[str, Any] | None) -> ForecastSpec:
    """A copy of ``spec`` whose model params are updated with ``params``; ``spec`` is untouched."""
    if not params:
        return spec
    model = spec.model.model_copy(update={"params": {**spec.model.params, **params}})
    return spec.model_copy(update={"model": model})


def summary_by_h(result: BacktestResult) -> pd.DataFrame:
    """Candidate metrics per step ahead ``h``, ascending."""
    horizons: list[int] = sorted({int(h) for h in result.cells["h"].to_pylist() if h is not None})
    rows: list[dict[str, float]] = []
    for h in horizons:
        cells = result.cells.filter(_at(result.cells, h))
        bench = result.bench_cells.filter(_at(result.bench_cells, h))
        metrics = summarize(cells, bench)
        rows.append({"h": float(h), **{k: metrics.get(k, float("nan")) for k in BY_H_COLUMNS[1:]}})
    frame = pd.DataFrame(rows, columns=BY_H_COLUMNS)
    frame["h"] = frame["h"].astype(int)
    return frame


def _at(table: pa.Table, h: int) -> Any:
    return pc.equal(table["h"], pa.scalar(h, table.schema.field("h").type))


def backtest_local(
    spec: SpecLike,
    plugin_cls: type[Forecaster] | None = None,
    *,
    params: Mapping[str, Any] | None = None,
    source: FeatureSource | None = None,
    as_of: datetime | None = None,
    grid: TimeGrid | None = None,
) -> LocalBacktest:
    """Run the worker's walk-forward backtest in-process.

    Args:
        spec: Spec model, YAML path or YAML text.
        plugin_cls: Candidate plugin class; defaults to the installed plugin the spec names.
        params: Model params merged over ``spec.model.params`` (the spec is not mutated).
        source: Feature source; defaults to :func:`peyto.features.build_feature_source`.
        as_of: Knowledge time of the read; defaults to now (UTC).
        grid: Time grid; defaults to the spec's grid.

    Raises:
        LookupError: If no ``plugin_cls`` is given and the spec's plugin is not installed.
        ValueError: If there is no history or nothing matured to score.
    """
    resolved = with_params(resolve_spec(spec), params)
    plugins = discover_plugins()
    cls = plugin_cls if plugin_cls is not None else plugin_class(resolved, plugins)
    feeds = source if source is not None else build_feature_source()
    result = run_backtest(
        resolved,
        resolve_grid(resolved, grid),
        feeds,
        cls,
        as_of or datetime.now(UTC),
        benchmark_cls=plugins[BENCHMARK_PLUGIN],
    )
    return LocalBacktest(result=result, by_h=summary_by_h(result), spec=resolved)
