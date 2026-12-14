"""storage.data_dir: validation, rendering, directory creation and the check."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from peyto.deploy import cli
from peyto.deploy.check import _ComposeLoader
from peyto.deploy.config import ConfigError, DeployConfig, load_config
from peyto.deploy.render import render
from peyto.deploy.storage import (
    PERSISTENT_VOLUMES,
    data_dir_problems,
    ensure_data_dirs,
    volume_dirs,
)

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "deploy" / "examples"
DEV: dict[str, Any] = {
    "version": 1,
    "name": "peyto",
    "target": "compose",
    "secrets": {"store": "none"},
    "sso": {"provider": "none"},
}


def _dev(data_dir: str | None) -> DeployConfig:
    return DeployConfig.model_validate({**DEV, "storage": {"data_dir": data_dir}})


@pytest.mark.parametrize(
    "bad", ["relative/dir", "./x", "~/peyto", "/", "/srv/../etc", "/srv/$HOME/peyto", "/a\nb"]
)
def test_data_dir_must_be_a_plain_absolute_path(bad: str) -> None:
    with pytest.raises(ValueError, match="data_dir"):
        _dev(bad)


def test_data_dir_is_normalised_and_defaults_to_unset() -> None:
    assert _dev("/srv/peyto/").storage.data_dir == "/srv/peyto"
    assert DeployConfig.model_validate(DEV).storage.data_dir is None


def test_data_dir_is_refused_for_aws(tmp_path: Path) -> None:
    aws = load_config(EXAMPLES / "aws.peyto.deploy.yaml").model_dump()
    aws["storage"] = {"data_dir": "/srv/peyto"}
    with pytest.raises(ValueError, match="compose targets only"):
        DeployConfig.model_validate(aws)


def test_unknown_storage_key_is_rejected() -> None:
    with pytest.raises(ValueError):
        DeployConfig.model_validate({**DEV, "storage": {"dir": "/x"}})


def test_without_data_dir_the_render_has_no_volumes() -> None:
    assert "volumes:" not in render(_dev(None))["compose.peyto.yaml"]


def test_with_data_dir_every_persistent_volume_is_bound_and_scratch_is_not() -> None:
    text = render(_dev("/srv/peyto"))["compose.peyto.yaml"]
    assert "      device: /srv/peyto/peyto/pgdata\n" in text
    assert "      device: /srv/peyto/peyto/peyto-runs\n" in text
    assert "workdir" not in text.split("\nvolumes:")[1]


def test_cloud_binds_minio_and_caddy_but_not_the_unused_mlartifacts() -> None:
    config = load_config(EXAMPLES / "cloud.peyto.deploy.yaml")
    config = config.model_copy(update={"storage": type(config.storage)(data_dir="/srv/p")})
    names = set(volume_dirs(config))
    assert {"miniodata", "caddy-data", "pgdata"} <= names
    assert "mlartifacts" not in names


def test_ensure_data_dirs_creates_the_missing_ones_and_is_idempotent(tmp_path: Path) -> None:
    config = _dev(str(tmp_path / "data"))
    created = ensure_data_dirs(config)
    assert tmp_path / "data" / "peyto" / "pgdata" in created
    assert all(path.is_dir() for path in volume_dirs(config).values())
    assert ensure_data_dirs(config) == []
    assert ensure_data_dirs(_dev(None)) == []


def test_problems_report_missing_dirs_and_an_unwritable_root(tmp_path: Path) -> None:
    config = _dev(str(tmp_path / "data"))
    assert f"missing data dir: {tmp_path / 'data'}" in data_dir_problems(config)
    ensure_data_dirs(config)
    assert data_dir_problems(config) == []
    if os.geteuid() != 0:
        (tmp_path / "data").chmod(0o500)
        try:
            assert "not writable" in data_dir_problems(config)[0]
        finally:
            (tmp_path / "data").chmod(0o700)
    assert data_dir_problems(_dev(None)) == []


class _Done:
    def __init__(self, stdout: str = "") -> None:
        self.stdout = stdout
        self.returncode = 0


def _file(tmp_path: Path, data_dir: Path) -> Path:
    path = tmp_path / "d.yaml"
    path.write_text(
        (EXAMPLES / "dev-data-dir.peyto.deploy.yaml")
        .read_text()
        .replace("/srv/peyto-data", str(data_dir))
    )
    return path


def test_check_fails_on_missing_dirs_and_compose_up_creates_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> _Done:
        calls.append(cmd)
        return _Done("2.32.4\n")

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    data = tmp_path / "data"
    cfg = _file(tmp_path, data)
    out = tmp_path / "out"
    base = ["-c", str(cfg), "--root", str(ROOT)]
    assert cli.main([*base, "render", "--out", str(out)]) == 0
    shutil.rmtree(data)  # render made them; check and compose see a fresh machine
    assert cli.main([*base, "check", "--out", str(out)]) == 1
    assert f"missing data dir: {data}" in capsys.readouterr().out
    assert cli.main([*base, "compose", "--out", str(out), "--", "ps"]) == 0
    assert not data.exists()  # only commands that may mount a volume create the folders
    assert cli.main([*base, "compose", "--out", str(out), "--", "up", "-d"]) == 0
    assert (data / "peyto" / "pgdata").is_dir()
    assert calls[-1][-2:] == ["up", "-d"]
    assert cli.main([*base, "check", "--out", str(out)]) == 0


def test_a_relative_data_dir_in_a_file_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _file(tmp_path, tmp_path).read_text().replace(str(tmp_path), "data")
    path = tmp_path / "bad.yaml"
    path.write_text(cfg)
    with pytest.raises(ConfigError, match="data_dir"):
        load_config(path)


def test_two_deployments_in_one_data_dir_get_their_own_folders() -> None:
    dev = _dev("/srv/p")
    other = dev.model_copy(update={"name": "second"})
    assert set(volume_dirs(dev).values()).isdisjoint(volume_dirs(other).values())


def test_a_file_where_a_folder_belongs_is_reported_and_refused(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.write_text("x")
    config = _dev(str(data))
    assert f"not a directory: {data}" in data_dir_problems(config)
    with pytest.raises(NotADirectoryError):
        ensure_data_dirs(config)


def test_render_creates_the_data_dirs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = tmp_path / "data"
    cfg = _file(tmp_path, data)
    out = str(tmp_path / "o")
    assert cli.main(["-c", str(cfg), "--root", str(ROOT), "render", "--out", out]) == 0
    assert (data / "peyto" / "pgdata").is_dir()
    assert f"created {data}" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("args", "creates"),
    [
        (["up", "-d"], True),
        (["--profile", "executor", "up", "-d"], True),
        (["--ansi", "never", "up"], True),
        (["watch"], True),
        (["scale", "api=2"], True),
        (["ps"], False),
        (["--profile", "x", "down", "-v"], False),
        (["logs", "api"], False),
        ([], False),
    ],
)
def test_only_commands_that_may_mount_a_volume_create_the_folders(
    args: list[str], creates: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd, **kw: _Done("2.32.4\n"))
    data = tmp_path / "data"
    cfg = _file(tmp_path, data)
    base = ["-c", str(cfg), "--root", str(ROOT)]
    out = str(tmp_path / "out")
    assert cli.main([*base, "render", "--out", out]) == 0
    shutil.rmtree(data)  # render made them; start from nothing
    assert cli.main([*base, "compose", "--out", out, "--", *args]) == 0
    assert data.exists() is creates


def test_every_volume_of_the_compose_files_is_persistent_or_listed_scratch() -> None:
    scratch = {"workdir-exp", "workdir-inf", "workdir-mon"}
    unused = {"compose": set(), "compose-cloud": {"mlartifacts"}}  # the overlay uses MinIO
    for target, extra in (("compose", ()), ("compose-cloud", ("compose.cloud.yaml",))):
        declared: set[str] = set()
        for name in ("compose.yaml", *extra):
            doc = yaml.load((ROOT / name).read_text(), Loader=_ComposeLoader)
            declared |= set(doc.get("volumes", {}))
        known = set(PERSISTENT_VOLUMES[target]) | scratch | unused[target]
        assert declared <= known, target
