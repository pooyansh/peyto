"""Notebook experimentation with ``peyto.experiment``.

Interactive:  uv run --with marimo marimo edit notebooks/experiment_example.py
Headless:     uv run --with marimo python notebooks/experiment_example.py

Runs on an in-memory feature source with synthetic daily data, so it needs no database.
Against the real feature store, drop ``source=`` and set ``PEYTO_FEATURE_SOURCE=feast``
plus ``FEAST_PG_HOST/PORT/DB/USER/PW`` (see docs/experiment.md).
"""

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import tempfile
    from datetime import UTC, datetime, timedelta

    import marimo as mo
    import pandas as pd

    HEADLESS = __name__ == "__main__"
    return HEADLESS, UTC, datetime, mo, pd, tempfile, timedelta


@app.cell
def _(mo):
    mo.md(
        """
        # Experimenting with `peyto.experiment`

        **Goal:** try a model change in a notebook and see what production would have seen,
        using the same frame builder and backtest code as the workers.

        **Done when:** the backtest summary by forecast step is on screen, a params override
        is compared with the spec's params, and the model is registered as a challenger that
        still needs a worker backtest before it can be promoted.
        """
    )
    return


@app.cell
def _():
    # config / inputs: a small spec on a fixed daily grid (whole local days, DST-safe)
    from peyto.specs.model import ForecastSpec

    DATASET = "target_daily"
    STEPS = 3
    spec = ForecastSpec.model_validate(
        {
            "metadata": {"name": "notebook_demo", "owner": "me"},
            "data": {
                "series_keys": ["entity_id"],
                "target": {"feature_view": DATASET, "column": "y"},
                "features": {
                    "feast_project": "peyto",
                    "feature_service": "demo",
                    "history_window": 30,
                    "history": {"feature_view": DATASET, "column": "y"},
                },
            },
            "time": {
                "timezone": "America/Toronto",
                "grid": {"kind": "fixed", "every": "1d"},
                "data_lag": "6h",
                "runs": [{"name": "daily", "on": "period", "steps": ["predict"]}],
            },
            "model": {
                "plugin": "seasonal_naive",
                "plugin_version": ">=0.1,<1",
                "params": {"season_length": 7},
            },
            "horizon": {"steps": STEPS, "gap": 0},
            "backtest": {"strategy": "expanding", "n_origins": 4, "step": 2, "metrics": ["wape"]},
            "monitoring": {"actuals": {"feature_service": "demo_actuals"}},
        }
    )
    return DATASET, STEPS, spec


@app.cell
def _(DATASET, UTC, datetime, spec):
    # load: synthetic history into an in-memory feature source, known since Jan 1
    from peyto.experiment._spec import resolve_grid
    from peyto.features import InMemoryFeatureSource
    from peyto.testing.synthetic import make_inputs

    grid = resolve_grid(spec, None)
    LOADED = datetime(2026, 1, 1, tzinfo=UTC)
    NOW = datetime(2026, 12, 8, 12, tzinfo=UTC)
    history = make_inputs(grid, n_series=3, n_periods=60).history
    source = InMemoryFeatureSource()
    source.add(DATASET, history, LOADED)
    return NOW, grid, history, source


@app.cell
def _(NOW, grid, mo, source, spec, timedelta):
    # explore: the entity rows production would send to the feature store for one origin
    from peyto.experiment import entity_frame
    from peyto.timegrid import last_complete, previous_periods

    origin = previous_periods(grid, last_complete(grid, NOW, timedelta(hours=6)).start, 10)[0].start
    entities = entity_frame(spec, [origin], source=source, grid=grid)
    mo.vstack([mo.md(f"**Entity rows for origin {origin:%Y-%m-%d}**"), entities])
    return entities, origin


@app.cell
def _(mo, origin, source, spec):
    # explore: inputs as of the origin's natural run time (period end + data_lag)
    from peyto.experiment import build_inputs

    inputs = build_inputs(spec, origin, source=source)
    mo.md(
        f"History rows: **{inputs.history.num_rows}**, "
        f"targets: {', '.join(f'{t:%Y-%m-%d}' for t in inputs.targets)}"
    )
    return (inputs,)


@app.cell
def _(NOW, mo, pd, source, spec):
    # explore: walk-forward backtest, the spec's params vs an override
    from peyto.experiment import backtest_local

    base = backtest_local(spec, source=source, as_of=NOW)
    override = backtest_local(spec, params={"season_length": 5}, source=source, as_of=NOW)
    comparison = pd.concat(
        [base.by_h.assign(season_length=7), override.by_h.assign(season_length=5)],
        ignore_index=True,
    )
    mo.vstack([mo.md("**Backtest by forecast step h**"), comparison])
    return base, comparison, override


@app.cell
def _(mo, spec, tempfile):
    # scratch: register the model as a challenger in a throwaway filesystem registry
    from peyto.experiment import register
    from peyto.plugins.seasonal_naive import SeasonalNaive, SeasonalNaiveParams
    from peyto.registry import ALIAS_CHAMPION, FilesystemRegistry

    registry = FilesystemRegistry(tempfile.mkdtemp(prefix="peyto-nb-"))
    model = SeasonalNaive(SeasonalNaiveParams(season_length=7))
    number = register(spec, model, registry=registry)
    version = registry.get_version(spec.metadata.name, number)
    champion = registry.resolve(spec.metadata.name, ALIAS_CHAMPION)
    mo.md(
        f"Registered **v{number}**, aliases {list(version.aliases)}, champion: {champion}.  \n"
        f"Tags: `{dict(version.tags)}`  \n"
        "No backtest evidence is attached, so the promotion gate refuses this version until "
        "a worker backtest (`POST /v1/runs {kind: backtest}`) has scored it."
    )
    return champion, number, version


@app.cell
def _(HEADLESS, STEPS, base, champion, comparison, entities, inputs, version):
    # Headless summary: printed only when run as `python notebooks/experiment_example.py`.
    if HEADLESS:
        print({"entity_rows": len(entities), "history_rows": inputs.history.num_rows})
        print(comparison.to_string(index=False))
        print({"tags": dict(version.tags), "champion": champion})
        assert list(base.by_h["h"]) == list(range(1, STEPS + 1))
        assert version.tags["source"] == "notebook"
        assert not version.tags.get("backtest_run_id")
        assert champion is None
    return


if __name__ == "__main__":
    app.run()
