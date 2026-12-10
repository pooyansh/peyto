"""The smoke test's lineage rule: any COMPLETED run of a job counts, not only the latest."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from compose_smoke import has_completed_run


@pytest.mark.parametrize(
    ("job", "expected"),
    [
        ({"runs": [{"state": "RUNNING"}, {"state": "COMPLETED"}]}, True),
        ({"runs": [{"state": "RUNNING"}], "latestRun": {"state": "RUNNING"}}, False),
        ({"latestRun": {"state": "COMPLETED"}}, True),
        ({"runs": [], "latestRun": None}, False),
        ({}, False),
    ],
)
def test_has_completed_run_accepts_any_completed_run(job: dict[str, Any], expected: bool) -> None:
    assert has_completed_run(job) is expected
