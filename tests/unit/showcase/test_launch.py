"""The local launch config: the showcase deploy file with a local data folder."""

from __future__ import annotations

from pathlib import Path

import pytest

from peyto.deploy.config import load_config
from showcase.launch import DEFAULT_DATA_DIR, TEMPLATE, local_config


def test_local_config_sets_data_dir_and_keeps_the_rest(tmp_path: Path) -> None:
    text = local_config(TEMPLATE.read_text(), tmp_path / "data")
    path = tmp_path / "deploy.local.yaml"
    path.write_text(text)

    config = load_config(path)

    assert config.storage.data_dir == str(tmp_path / "data")
    assert config.name == "peyto"
    assert config.models.executor == "docker"


def test_default_data_dir_is_git_ignored_under_showcase_out() -> None:
    assert DEFAULT_DATA_DIR.parts[-3:] == ("showcase", "out", "data")


@pytest.mark.parametrize("bad", [Path("relative/dir"), Path("/abs/$HOME/x")])
def test_rejects_relative_or_dollar_paths(bad: Path) -> None:
    with pytest.raises(ValueError, match="absolute path"):
        local_config(TEMPLATE.read_text(), bad)


def test_rejects_a_template_without_one_data_dir_line() -> None:
    with pytest.raises(ValueError, match="one data_dir line"):
        local_config("version: 1\nname: peyto\n", Path("/tmp/x"))
