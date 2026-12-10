"""Compose smoke tests (see docs/deploy.md).

Excluded from the default run; select them with ``pytest -m compose tests/smoke``. The dev test
needs a running ``peyto-smoke`` stack. The cloud test starts and removes the cloud overlay
(project ``peyto-cloud``, Docker needed) and runs only with ``PEYTO_SMOKE_CLOUD=1``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import compose_smoke

pytestmark = pytest.mark.compose


def test_full_stack_forecast_flows_through_the_compose_containers() -> None:
    assert compose_smoke.main([]) == 0


@pytest.mark.skipif(os.environ.get("PEYTO_SMOKE_CLOUD") != "1", reason="set PEYTO_SMOKE_CLOUD=1")
def test_cloud_overlay_forecast_flows_through_the_front_door() -> None:
    assert compose_smoke.main(["--cloud"]) == 0
