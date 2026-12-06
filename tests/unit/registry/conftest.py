"""Fixtures for registry tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from contract import save_model

from peyto.contracts import ArtifactManifest


@pytest.fixture
def saved_model(tmp_path: Path) -> tuple[Path, ArtifactManifest]:
    directory = tmp_path / "saved"
    _, artifact = save_model(directory)
    return directory, artifact
