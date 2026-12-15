"""The SQL of the by-h aggregation."""

from __future__ import annotations

from showcase.ops import _BY_H_SQL

JOB = "00000000-0000-0000-0000-000000000001"
RUN = "00000000-0000-0000-0000-0000000000aa"


def test_by_h_sql_scores_the_attempt_of_the_given_run() -> None:
    sql = _BY_H_SQL.format(job=JOB, run=RUN)

    assert f"job_id = '{JOB}'" in sql
    assert f"SELECT attempt FROM core.runs WHERE id = '{RUN}'" in sql
