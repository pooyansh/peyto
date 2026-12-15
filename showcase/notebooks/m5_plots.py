"""Matplotlib figures of the M5 notebooks (needs ``--with matplotlib``)."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

__all__ = [
    "plot_by_h",
    "plot_daily_totals",
    "plot_day_of_week",
    "plot_forecasts",
    "plot_zero_share",
]

FIGSIZE = (9, 3.2)


def plot_daily_totals(totals: pd.Series) -> Figure:
    """Total daily units over time, with a 28-day rolling mean."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(totals.index, totals.to_numpy(), lw=0.6, alpha=0.6, label="daily")
    ax.plot(totals.index, totals.rolling(28).mean().to_numpy(), lw=1.6, label="28-day mean")
    ax.set(title="Total units per day", ylabel="units")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_day_of_week(by_weekday: pd.Series) -> Figure:
    """Mean daily total by weekday."""
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(list(by_weekday.index), by_weekday.to_numpy())
    ax.set(title="Mean daily units by weekday", ylabel="units")
    fig.tight_layout()
    return fig


def plot_zero_share(shares: pd.Series) -> Figure:
    """Histogram of each series' share of zero-sales days."""
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(shares.to_numpy(), bins=20)
    ax.set(title="Zero-sales days per series", xlabel="share of days with y = 0", ylabel="series")
    fig.tight_layout()
    return fig


def plot_by_h(table: pd.DataFrame, metric: str = "wape") -> Figure:
    """``metric`` by step ahead ``h``, one line per model."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for model, part in table.groupby("model"):
        ax.plot(part["h"], part[metric], marker="o", ms=3, label=str(model))
    ax.set(title=f"{metric.upper()} by step ahead", xlabel="h (days)", ylabel=metric)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_forecasts(
    forecasts: pd.DataFrame, actuals: pd.DataFrame, series_ids: Sequence[str]
) -> Figure:
    """Forecast mean and q10-q90 band per origin against actuals, one panel per series."""
    fig, axes = plt.subplots(len(series_ids), 1, figsize=(9, 2.8 * len(series_ids)), squeeze=False)
    for ax, sid in zip(axes[:, 0], series_ids, strict=True):
        part = forecasts[forecasts["series_id"] == sid]
        first, last = part["ds"].min(), part["ds"].max()
        seen = actuals[(actuals["series_id"] == sid) & actuals["ds"].between(first, last)]
        ax.plot(seen["ds"], seen["y"], color="black", lw=1, label="actual")
        for i, (_, origin_rows) in enumerate(part.groupby("origin")):
            rows = origin_rows.sort_values("ds")
            ax.fill_between(rows["ds"], rows["q10"], rows["q90"], alpha=0.25, color="C0")
            ax.plot(
                rows["ds"], rows["yhat"], color="C0", lw=1.2, label="forecast" if i == 0 else None
            )
        ax.set(title=sid, ylabel="units")
        ax.legend(loc="upper left")
    fig.tight_layout()
    return fig
