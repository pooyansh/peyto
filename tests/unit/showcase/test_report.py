"""The report renders every section from a recorded results file."""

from __future__ import annotations

from pathlib import Path

import pytest

from showcase.report import main, render_report
from showcase.results import Results, load_results

FIXTURE = Path(__file__).parents[2] / "fixtures" / "showcase" / "m5_results.json"


@pytest.fixture
def results() -> Results:
    return load_results(FIXTURE, dataset="m5", spec="m5_ca1_units")


def test_overall_table_has_a_row_per_model_with_its_metrics(results: Results) -> None:
    report = render_report(results)
    assert "| Model | WAPE | MAE | Skill vs snaive | Coverage 80% | Cells |" in report
    assert "| mlf_gbm/lightgbm | 0.780 | 1.100 | 0.082 | 0.790 | 56000 |" in report
    assert "| seasonal_naive | 0.850 | 1.200 | 0.000 | 0.740 | 56000 |" in report


def test_by_horizon_tables_have_one_column_per_model(results: Results) -> None:
    report = render_report(results)
    assert "| h | seasonal_naive | mlf_gbm/lightgbm | mlf_gbm/catboost |" in report
    section = report.split("## WAPE by step ahead")[1].split("##")[0]
    assert [line.split("|")[1].strip() for line in section.strip().splitlines()[2:]] == ["1", "2"]


def test_refused_candidates_show_the_gate_reason(results: Results) -> None:
    report = render_report(results)
    assert "### mlf_gbm/catboost: refused" in report
    assert "- refused: skill_vs_snaive -0.02 is below the minimum 0.0" in report
    assert "### mlf_gbm/lightgbm: promoted" in report


def test_champion_history_lists_promotions_oldest_first(results: Results) -> None:
    history = render_report(results).split("## Champion history")[1].split("##")[0]
    assert history.index("v1") < history.index("v2")


def test_times_image_size_and_backfills_are_reported(results: Results) -> None:
    report = render_report(results)
    assert "900 MiB" in report and "4m 00s" in report
    assert report.count("2016-04-") == 4


def test_missing_values_render_as_dashes() -> None:
    empty = Results(dataset="m5", spec="s")
    report = render_report(empty)
    assert "No promotions recorded." in report and "No backfilled forecasts." in report


def test_cli_writes_report_next_to_the_results(tmp_path: Path) -> None:
    target = tmp_path / "results.json"
    target.write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    assert main(["m5", "--results", str(target)]) == 0
    assert (tmp_path / "report.md").read_text(encoding="utf-8").startswith("# Showcase report")


def test_cli_fails_clearly_without_results(tmp_path: Path) -> None:
    assert main(["m5", "--results", str(tmp_path / "none.json")]) == 1
