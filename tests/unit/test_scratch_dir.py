"""scripts/cloud_check.scratch_dir: the secrets directory survives only with --keep."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from cloud_check import scratch_dir


def test_scratch_dir_is_removed_on_exit_without_keep() -> None:
    with scratch_dir("peyto-test-", keep=False) as path:
        (path / "secret").write_text("x")
    assert not path.exists()


def test_scratch_dir_survives_with_keep_and_prints_its_path(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with scratch_dir("peyto-test-", keep=True) as path:
        (path / "secret").write_text("x")
    try:
        assert (path / "secret").read_text() == "x"
        assert str(path) in capsys.readouterr().out
        assert path.stat().st_mode & 0o777 == 0o700
    finally:
        (path / "secret").unlink()
        path.rmdir()
