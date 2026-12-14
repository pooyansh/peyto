"""Render ``results.json`` of a showcase run as a Markdown report.

    uv run python -m showcase.report m5 [--results PATH] [--out PATH]

The report reads only the results file (no stack needed): overall backtest metrics per model,
accuracy by step ahead ``h``, the promotion gate's verdicts with reasons, the champion history,
wall times, image size and the backfilled forecasts.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from showcase.results import ModelRecord, Results, load_results

__all__ = ["main", "render_report"]

OUT_DIR = Path(__file__).resolve().parent / "out" / "m5"
OVERALL = (("wape", "WAPE"), ("mae", "MAE"), ("skill_vs_snaive", "Skill vs snaive"))
OPTIONAL = (("coverage80", "Coverage 80%"),)
MIB = 1024 * 1024
NA = "-"


def _num(value: float | None, digits: int = 3) -> str:
    return NA if value is None else f"{value:.{digits}f}"


def _seconds(value: float | None) -> str:
    if value is None:
        return NA
    minutes, secs = divmod(round(value), 60)
    return f"{minutes}m {secs:02d}s" if minutes else f"{secs}s"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]
    return "\n".join(lines)


def _overall(models: Sequence[ModelRecord]) -> str:
    columns = [*OVERALL, *OPTIONAL]
    rows = [
        [
            m.label,
            *(_num(m.metrics.get(key)) for key, _ in columns),
            _num(m.metrics.get("n_cells"), 0),
        ]
        for m in models
    ]
    return _table(["Model", *(title for _, title in columns), "Cells"], rows)


def _by_h(models: Sequence[ModelRecord], pick: Callable[[ModelRecord, int], float | None]) -> str:
    horizons = sorted({row.h for m in models for row in m.by_h})
    rows = [[str(h), *(_num(pick(m, h)) for m in models)] for h in horizons]
    return _table(["h", *(m.label for m in models)], rows)


def _lookup(field: str) -> Callable[[ModelRecord, int], float | None]:
    def pick(model: ModelRecord, h: int) -> float | None:
        row = next((r for r in model.by_h if r.h == h), None)
        return None if row is None else getattr(row, field)  # type: ignore[no-any-return]

    return pick


def _gates(models: Sequence[ModelRecord]) -> str:
    lines: list[str] = []
    for m in models:
        lines.append(f"### {m.label}: {m.verdict}")
        if m.reasons:
            lines += [f"- refused: {reason}" for reason in m.reasons]
        if m.gate:
            checks = m.gate.get("checks", [])
            lines += [
                f"- `{c['name']}` {c['status']}" + (f": {c['reason']}" if c.get("reason") else "")
                for c in checks
            ]
        lines.append("")
    return "\n".join(lines).rstrip()


def _champions(results: Results) -> str:
    if not results.promotions:
        return "No promotions recorded."
    rows = [
        [
            str(p.get("created_at", NA))[:19],
            p.get("kind", NA),
            NA if p.get("from_version") is None else f"v{p['from_version']}",
            f"v{p.get('to_version', '?')}",
            str(p.get("actor", NA)),
            str(p.get("reason", "")),
        ]
        for p in reversed(results.promotions)  # the API lists newest first
    ]
    return _table(["When (UTC)", "Kind", "From", "To", "By", "Reason"], rows)


def _timings(results: Results) -> str:
    rows = [
        [m.label, _seconds(m.backtest_seconds), _seconds(m.train_seconds)] for m in results.models
    ]
    table = _table(["Model", "Backtest", "Train"], rows)
    images = [
        f"- `{i.plugin}`: {i.ref}, "
        + (NA if i.size_bytes is None else f"{i.size_bytes / MIB:,.0f} MiB")
        + f", built in {_seconds(i.build_seconds)}"
        for i in results.images
    ]
    steps = ", ".join(f"{name} {_seconds(secs)}" for name, secs in results.done.items())
    return "\n\n".join(filter(None, [table, "\n".join(images), f"Steps: {steps}" if steps else ""]))


def _backfills(results: Results) -> str:
    if not results.backfills:
        return "No backfilled forecasts."
    rows = [
        [
            f"{b.origin:%Y-%m-%d %H:%M}",
            NA if b.model_version is None else f"v{b.model_version}",
            NA if b.n_rows is None else str(b.n_rows),
            _seconds(b.seconds),
        ]
        for b in sorted(results.backfills, key=lambda b: b.origin)
    ]
    return _table(["Origin (UTC)", "Model", "Rows", "Time"], rows)


def render_report(results: Results) -> str:
    """The report for ``results`` as Markdown."""
    models = results.models
    parts = [
        f"# Showcase report: {results.dataset} ({results.spec})",
        "Backtest metrics are scored over the spec's origins against the actual sales; "
        "WAPE is the sum of absolute errors over the sum of sales, so lower is better. "
        "Skill is relative to the seasonal naive benchmark of the same spec.",
        "## Overall",
        _overall(models),
        "## WAPE by step ahead",
        _by_h(models, _lookup("wape")),
        "## MAE by step ahead",
        _by_h(models, _lookup("mae")),
        "## Promotion gate",
        _gates(models),
        "## Champion history",
        _champions(results),
        "## Run times and images",
        _timings(results),
        "## Backfilled forecasts",
        _backfills(results),
    ]
    return "\n\n".join(parts) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Write ``report.md`` next to the results file."""
    parser = argparse.ArgumentParser(description="Render the showcase report.")
    parser.add_argument("dataset", choices=["m5"])
    parser.add_argument("--results", type=Path, default=OUT_DIR / "results.json")
    parser.add_argument("--out", type=Path, default=None, help="default: report.md next to results")
    args = parser.parse_args(argv)
    if not args.results.exists():
        print(
            f"no results at {args.results}; run `python -m showcase.run m5` first", file=sys.stderr
        )
        return 1
    results = load_results(args.results, dataset=args.dataset, spec="")
    out = args.out or args.results.with_name("report.md")
    out.write_text(render_report(results), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
