"""Every registered plugin must pass the conformance gate."""

from __future__ import annotations

import pytest

from peyto.conformance import run_conformance
from peyto.plugins.discovery import discover_plugins


@pytest.mark.parametrize("name", sorted(discover_plugins()))
def test_registered_plugin_conforms(name: str) -> None:
    report = run_conformance(discover_plugins()[name])
    assert report.ok, f"{name} failed conformance: {dict(report.failed)}"
