"""Compose smoke test: needs a running ``peyto-smoke`` stack (see docs/deploy.md).

Excluded from the default run; select it with ``pytest -m compose tests/smoke``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import compose_smoke

pytestmark = pytest.mark.compose


def test_full_stack_forecast_flows_through_the_compose_containers() -> None:
    assert compose_smoke.main() == 0
