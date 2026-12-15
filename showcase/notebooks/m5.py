"""M5 showcase notebook: the data, the experiment and the official forecasts.

Interactive:  uv run --with marimo --with matplotlib marimo edit showcase/notebooks/m5.py
Headless:     uv run --with marimo --with matplotlib python showcase/notebooks/m5.py

With the LightGBM model in the comparison, add the plugin and LightGBM:
  uv run --with marimo --with matplotlib --with lightgbm \
    --with-editable . --with-editable showcase/plugins/peyto-mlforecast \
    python showcase/notebooks/m5.py

Needs showcase/out/m5.parquet (``uv run python -m showcase.data.m5 --out showcase/out/m5.parquet``).
The last section reads official forecasts from a running stack: set PEYTO_API_KEY (a viewer key)
and, if the API is not on http://localhost:8000, PEYTO_API_URL. Without them it says so and stops.
Helpers shared with showcase/notebooks/m5.ipynb live in showcase/notebooks/m5_lib.py.
"""

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import sys
    from pathlib import Path

    import marimo as mo

    return Path, mo, os, sys


@app.cell
def _(Path, mo, os, sys):
    # Find the repository root from the working directory or this file, make it importable.
    _start = Path(globals().get("__file__", os.getcwd()))
    _candidates = [_start.resolve(), Path.cwd().resolve()]
    ROOT = next(
        p
        for c in _candidates
        for p in (c, *c.parents)
        if (p / "pyproject.toml").is_file() and (p / "showcase").is_dir()
    )
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    HEADLESS = __name__ == "__main__"
    from showcase.notebooks import m5_lib as lib

    mo.md("# M5 model showcase\n\nData, experiment and official forecasts of `m5_ca1_units`.")
    return HEADLESS, ROOT, lib


@app.cell
def _(HEADLESS, Path, ROOT, lib, mo, os):
    # config: all paths and sizes in one place
    DATA = Path(os.environ.get("M5_PARQUET", ROOT / "showcase" / "out" / "m5.parquet"))
    EVENTS = DATA.with_name("m5_events.parquet")
    SPEC_FILE = ROOT / "showcase" / "specs" / "m5_ca1_units.yaml"
    size = mo.ui.dropdown(
        {"quick (20 series, 3 origins)": (20, 3), "more (60 series, 8 origins)": (60, 8)},
        value="quick (20 series, 3 origins)",
        label="Backtest size",
    )
    if HEADLESS and not DATA.is_file():
        print(lib.missing_data_message(DATA))
    mo.vstack([mo.md(f"Data file: `{DATA}`"), size])
    return DATA, EVENTS, SPEC_FILE, size


@app.cell
def _(DATA, lib, mo):
    # data: stop gracefully when the file is missing
    mo.stop(not DATA.is_file(), mo.md(lib.missing_data_message(DATA)))
    frame = lib.load_observations(DATA)
    summary = lib.series_summary(frame)
    mo.md(
        f"## Data\n\n**{summary['series']}** series, {summary['rows']:,} rows, "
        f"{summary['first_day']} to {summary['last_day']} ({summary['days']} days)."
    )
    return frame, summary


@app.cell
def _(frame, lib, mo):
    from showcase.notebooks import m5_plots as plots

    totals = lib.daily_totals(frame)
    weekday = lib.day_of_week(frame)
    zeros = lib.zero_share(frame)
    mo.vstack(
        [
            mo.md("## EDA"),
            plots.plot_daily_totals(totals),
            mo.hstack([plots.plot_day_of_week(weekday), plots.plot_zero_share(zeros)]),
            mo.md(
                f"Median share of zero-sales days per series: **{zeros.median():.0%}**; "
                f"{(zeros > 0.5).sum()} series sell on fewer than half the days."
            ),
        ]
    )
    return plots, totals, weekday, zeros


@app.cell
def _(EVENTS, frame, lib, mo):
    top = lib.top_series(frame, 10)
    events = lib.load_events(EVENTS)
    if events is None:
        effect = mo.md(f"`{EVENTS}` is missing; events and SNAP days are skipped.")
    else:
        effect = mo.vstack(
            [mo.md("Mean total units on event and SNAP (CA) days vs the others"),
             lib.events_vs_sales(frame, events)]
        )  # fmt: skip
    mo.vstack([mo.md("**Top 10 series by units**"), top, effect])
    return events, top


@app.cell
def _(lib, mo):
    # experiment: the LightGBM model is optional
    with_gbm = lib.GBM_PLUGIN in lib.available_plugins()
    mo.md(
        "## Experiment\n\nLocal walk-forward backtest with `peyto.experiment`, on the in-memory "
        "feature source. "
        + (
            "`mlf_gbm` is installed: seasonal_naive and LightGBM are compared."
            if with_gbm
            else lib.gbm_missing_help()
        )
    )
    return (with_gbm,)


@app.cell
def _(SPEC_FILE, frame, lib, mo, plots, size, with_gbm):
    n_series, n_origins = size.value
    by_h, overall = lib.run_backtests(
        frame, SPEC_FILE, n_series=n_series, n_origins=n_origins, with_gbm=with_gbm
    )
    mo.vstack(
        [
            mo.md(
                "**Overall WAPE** "
                + ", ".join(f"{m}: {v:.3f}" for m, v in overall.items())
                + f" ({n_series} busiest series, {n_origins} weekly origins)"
            ),
            plots.plot_by_h(by_h, "wape"),
            plots.plot_by_h(by_h, "mae"),
            by_h,
        ]
    )
    return by_h, n_origins, n_series, overall


@app.cell
def _(frame, lib, mo):
    # official forecasts: read what the stack published through the API
    forecasts = None
    series_shown = list(lib.top_series(frame, 3).index)
    origins = lib.backfill_origins()
    problem = None
    try:
        forecasts = lib.fetch_forecasts("m5_ca1_units", origins, series_shown)
    except lib.ApiUnavailable as exc:
        problem = f"{exc}\n\n{lib.STACK_HELP}"
    mo.md("## Official forecasts\n\n" + (problem or f"{len(forecasts)} forecast rows read."))
    return forecasts, origins, problem, series_shown


@app.cell
def _(forecasts, frame, mo, plots, series_shown):
    mo.stop(forecasts is None)
    mo.vstack([plots.plot_forecasts(forecasts, frame, series_shown)])
    return


@app.cell
def _(HEADLESS, by_h, forecasts, overall, summary, top, totals, weekday, zeros):
    # Headless summary: printed only when run as `python showcase/notebooks/m5.py`.
    if HEADLESS:
        print(summary)
        print(weekday.round(0).to_dict())
        print(top.head(3))
        print(by_h.groupby("model")[["wape", "mae"]].mean().round(3))
        print({"forecast_rows": None if forecasts is None else len(forecasts)})
        assert summary["series"] > 0 and summary["days"] == len(totals)
        assert 0.0 <= zeros.min() <= zeros.max() <= 1.0
        assert len(weekday) == 7
        assert list(by_h.loc[by_h["model"] == "seasonal_naive", "h"]) == list(range(1, 29))
        assert all(0 < v < 2 for v in overall.values())
    return


if __name__ == "__main__":
    app.run()
