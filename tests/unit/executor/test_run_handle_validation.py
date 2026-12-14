"""Run handles from the database, container labels or the launcher are checked before use."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from peyto.executor.docker import DockerExecutor, bind
from peyto.executor.launcher_client import LauncherExecutor
from peyto.executor.port import ExecutorError, InvalidRunHandle, RunHandle
from peyto.executor.rundir import remove_launch_dir
from peyto.executor.subprocess import SubprocessExecutor

KEY = "a" * 32
LAUNCH = "0123456789abcdef"
NOW = datetime(2026, 12, 12, tzinfo=UTC)


def _json(**changes: Any) -> dict[str, Any]:
    body = {
        "kind": "docker", "role": "train", "run_key": KEY, "launch_id": LAUNCH, "ref": "cid",
        "run_dir": "", "image": None, "started_at": "2026-12-12T00:00:00Z", "queue": None,
    }  # fmt: skip
    return {**body, **changes}


def _handle(run_dir: Path | str, **changes: Any) -> RunHandle:
    return RunHandle.from_json(_json(run_dir=str(run_dir), **changes))


BAD_KEYS = ["", "../etc", KEY.upper(), "a" * 31, "a" * 33, f"{KEY[:-3]}/..", "a" * 31 + "\n"]
BAD_LAUNCHES = ["", "..", "0123456789abcde", "0123456789abcdef0", "../../../x", "g" * 16]


@pytest.mark.parametrize("key", BAD_KEYS)
def test_from_json_rejects_a_malformed_run_key(key: str) -> None:
    with pytest.raises(InvalidRunHandle):
        RunHandle.from_json(_json(run_key=key))


@pytest.mark.parametrize("launch", BAD_LAUNCHES)
def test_from_json_rejects_a_malformed_launch_id(launch: str) -> None:
    with pytest.raises(InvalidRunHandle):
        RunHandle.from_json(_json(launch_id=launch))


def test_an_invalid_handle_is_a_value_error_and_an_executor_error() -> None:
    with pytest.raises(ValueError):
        RunHandle.from_json(_json(run_key="x"))
    assert issubclass(InvalidRunHandle, ExecutorError)


def test_from_json_accepts_the_real_formats() -> None:
    handle = RunHandle.from_json(_json())
    assert handle.run_key == KEY and handle.launch_id == LAUNCH


def test_docker_skips_containers_with_path_like_labels() -> None:
    client = MagicMock()
    client.version.return_value = {"ApiVersion": "1.47"}
    client.info.return_value = {"LiveRestoreEnabled": True}
    evil = MagicMock(
        id="evil",
        labels={
            "peyto.run_key": "../../..",
            "peyto.launch_id": LAUNCH,
            "peyto.started_at": NOW.isoformat(),
        },
    )
    client.containers.list.return_value = [evil]
    executor = DockerExecutor(bind(Path("/runs")), client=client, deployment="dep")
    assert executor.list_runs() == []


def test_launcher_list_runs_skips_malformed_handles(tmp_path: Path) -> None:
    body = [_json(run_key="../x"), _json()]
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body)),
        base_url="http://launcher",
    )
    executor = LauncherExecutor("http://launcher", tmp_path, token="t", client=client)
    assert [h.run_key for h in executor.list_runs()] == [KEY]


def _launch_dir(root: Path) -> Path:
    target = root / KEY / "launches" / LAUNCH / "out"
    target.mkdir(parents=True)
    (target / "result.json").write_text("{}")
    return root / KEY / "launches" / LAUNCH


def test_remove_launch_dir_removes_a_launch_under_the_root(tmp_path: Path) -> None:
    launch = _launch_dir(tmp_path)
    remove_launch_dir(str(tmp_path / KEY), KEY, LAUNCH, runs_root=tmp_path)
    assert not launch.exists() and (tmp_path / KEY).is_dir()


def test_remove_launch_dir_refuses_a_run_dir_outside_the_root(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    root.mkdir()
    victim = _launch_dir(tmp_path / "elsewhere")
    with pytest.raises(InvalidRunHandle):
        remove_launch_dir(str(tmp_path / "elsewhere" / KEY), KEY, LAUNCH, runs_root=root)
    assert victim.exists()


def test_remove_launch_dir_refuses_a_run_dir_not_named_by_the_key(tmp_path: Path) -> None:
    launch = _launch_dir(tmp_path)
    with pytest.raises(InvalidRunHandle):
        remove_launch_dir(str(tmp_path), KEY, LAUNCH, runs_root=tmp_path)  # the root itself
    assert launch.exists()


def test_remove_launch_dir_refuses_a_symlinked_run_dir(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    root.mkdir()
    victim = _launch_dir(tmp_path / "elsewhere")
    (root / KEY).symlink_to(tmp_path / "elsewhere" / KEY)
    with pytest.raises(InvalidRunHandle):
        remove_launch_dir(str(root / KEY), KEY, LAUNCH, runs_root=root)
    assert victim.exists()


def test_remove_launch_dir_rejects_malformed_ids(tmp_path: Path) -> None:
    with pytest.raises(InvalidRunHandle):
        remove_launch_dir(str(tmp_path / KEY), KEY, "../..", runs_root=tmp_path)


def test_subprocess_cleanup_will_not_delete_outside_the_run_dir(tmp_path: Path) -> None:
    victim = tmp_path / "precious"
    (victim / "launches" / LAUNCH).mkdir(parents=True)
    handle = _handle(victim, kind="subprocess")  # run_dir is not named after the run key
    with pytest.raises(InvalidRunHandle):
        SubprocessExecutor().cleanup(handle)
    assert (victim / "launches" / LAUNCH).exists()


def test_launcher_cleanup_will_not_delete_outside_the_runs_root(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    root.mkdir()
    victim = _launch_dir(tmp_path / "elsewhere")
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(204)),
        base_url="http://launcher",
    )
    executor = LauncherExecutor("http://launcher", root, token="t", client=client)
    with pytest.raises(InvalidRunHandle):
        executor.cleanup(_handle(tmp_path / "elsewhere" / KEY, kind="launcher"))
    assert victim.exists()
