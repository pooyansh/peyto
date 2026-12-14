"""The build-time sandbox: resource limits and the user the smoke run uses."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from peyto.executor.port import ImageRef
from peyto.images import smoke
from peyto.images.sandbox import RUNNER_USER, sandbox_command

IMAGE = ImageRef.parse(f"registry.example.com/peyto/models@sha256:{'a' * 64}")


def _value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_sandbox_command_bounds_memory_processes_and_cpus() -> None:
    argv = sandbox_command(IMAGE, ["describe"])

    assert _value(argv, "--network") == "none" and "--read-only" in argv
    assert _value(argv, "--memory") == _value(argv, "--memory-swap")  # no swap
    assert int(_value(argv, "--pids-limit")) > 0
    assert float(_value(argv, "--cpus")) > 0
    assert argv.index("--memory") < argv.index(str(IMAGE))  # options precede the image


def test_smoke_user_is_the_host_user_when_not_root(tmp_path: Path) -> None:
    if os.getuid() == 0:
        pytest.skip("runs as root")
    assert smoke._container_user(tmp_path) == f"{os.getuid()}:{os.getgid()}"


def test_smoke_user_is_never_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chowned: list[tuple[str, int, int]] = []
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "f").write_text("x")
    monkeypatch.setattr(smoke.os, "getuid", lambda: 0)
    monkeypatch.setattr(smoke.os, "chown", lambda p, u, g: chowned.append((str(p), u, g)))

    assert smoke._container_user(tmp_path) == RUNNER_USER
    assert {Path(p).name for p, _, _ in chowned} >= {tmp_path.name, "out", "f"}
    assert all((u, g) == (10001, 10001) for _, u, g in chowned)


@pytest.mark.parametrize(("host", "expected"), [(1, "1"), (2, "2"), (16, "2"), (None, "1")])
def test_cpu_limit_never_exceeds_the_host(
    monkeypatch: pytest.MonkeyPatch, host: int | None, expected: str
) -> None:
    from peyto.images import sandbox

    monkeypatch.setattr(sandbox.os, "cpu_count", lambda: host)
    assert sandbox.cpu_limit() == expected
    assert _value(sandbox_command(IMAGE, ["x"]), "--cpus") == expected
