"""The generated build context of a model image."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from peyto.executor.port import ImageRef
from peyto.images.context import ContextError, render_dockerfile, write_context
from peyto.images.lock import LocalDist, Lock
from peyto.images.process import CommandResult

GOLDEN = Path(__file__).parent / "golden" / "Dockerfile.model"
BASE = ImageRef.parse(f"registry.example.com/peyto/models@sha256:{'a' * 64}")


class _FakeBuilder:
    """Stands in for ``uv build --wheel``: drops a wheel into ``--out-dir``."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(
        self, argv: Sequence[str], *, cwd: Path | None = None, env: Mapping[str, str] | None = None
    ) -> CommandResult:
        self.calls.append(list(argv))
        out = Path(argv[argv.index("--out-dir") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "plug-1.0.0-py3-none-any.whl").write_bytes(b"wheel")
        return CommandResult(0)


def test_context_matches_golden(tmp_path: Path) -> None:
    root = write_context(
        tmp_path / "ctx", base=BASE, plugin="needs_extra_dep", lock=Lock((), ()), run=_FakeBuilder()
    )

    assert (root / "Dockerfile").read_text("utf-8") == GOLDEN.read_text("utf-8")


def test_context_writes_the_lock_lines(tmp_path: Path) -> None:
    lock = Lock(("a==1", "b==2"), ())

    root = write_context(tmp_path / "ctx", base=BASE, plugin="p", lock=lock, run=_FakeBuilder())

    assert (root / "requirements.lock").read_text("utf-8") == "a==1\nb==2\n"
    assert (root / "requirements.local").read_text("utf-8") == ""
    assert (root / "wheels").is_dir()


def test_context_copies_local_wheels(tmp_path: Path) -> None:
    project = tmp_path / "plug"
    project.mkdir()
    prebuilt = tmp_path / "dep-2.0.0-py3-none-any.whl"
    prebuilt.write_bytes(b"prebuilt")
    lock = Lock(
        ("dep==2.0.0", "plug==1.0.0"),
        (LocalDist("plug", "1.0.0", project, True), LocalDist("dep", "2.0.0", prebuilt, False)),
    )
    builder = _FakeBuilder()

    root = write_context(tmp_path / "ctx", base=BASE, plugin="p", lock=lock, run=builder)

    assert sorted(p.name for p in (root / "wheels").iterdir()) == [
        "dep-2.0.0-py3-none-any.whl",
        "plug-1.0.0-py3-none-any.whl",
    ]
    assert len(builder.calls) == 1
    assert builder.calls[0][:3] == ["uv", "build", "--wheel"]
    assert builder.calls[0][-1] == str(project)


def test_failing_wheel_build_fails_the_context(tmp_path: Path) -> None:
    def failing(
        argv: Sequence[str], *, cwd: Path | None = None, env: Mapping[str, str] | None = None
    ) -> CommandResult:
        return CommandResult(1, stderr="no build backend")

    lock = Lock(("plug==1",), (LocalDist("plug", "1", tmp_path, True),))

    with pytest.raises(ContextError, match="no build backend"):
        write_context(tmp_path / "ctx", base=BASE, plugin="p", lock=lock, run=failing)


def test_describe_always_names_plugin() -> None:
    text = render_dockerfile(BASE, "my_plugin")

    assert "peyto-model-runner describe --plugin my_plugin >" in text


@pytest.mark.parametrize("plugin", ["", "a b", "x;rm -rf /", "$(id)", "a\nRUN id"])
def test_unsafe_plugin_names_are_refused(plugin: str) -> None:
    with pytest.raises(ContextError, match="plugin name"):
        render_dockerfile(BASE, plugin)


def test_wheel_version_must_equal_the_lock_pin(tmp_path: Path) -> None:
    lock = Lock(("plug==9.9.9",), (LocalDist("plug", "9.9.9", tmp_path, True),))

    with pytest.raises(ContextError, match=r"plug.*1\.0\.0.*9\.9\.9"):
        write_context(tmp_path / "ctx", base=BASE, plugin="p", lock=lock, run=_FakeBuilder())


def test_local_distributions_are_installed_without_the_index(tmp_path: Path) -> None:
    wheel = tmp_path / "My_Plug-1.0.0-py3-none-any.whl"
    wheel.write_bytes(b"w")
    lock = Lock(("dep==2.0.0", "my-plug==1.0.0"), (LocalDist("my-plug", "1.0.0", wheel, False),))

    root = write_context(tmp_path / "ctx", base=BASE, plugin="p", lock=lock, run=_FakeBuilder())

    assert (root / "requirements.local").read_text("utf-8") == "my-plug==1.0.0\n"
    assert (root / "requirements.lock").read_text("utf-8") == "dep==2.0.0\n"
    dockerfile = (root / "Dockerfile").read_text("utf-8")
    assert "--no-index --find-links /tmp/wheels -r /tmp/requirements.local" in dockerfile
    public = [line for line in dockerfile.splitlines() if "-r /tmp/requirements.lock" in line]
    assert public and "--find-links" not in public[0]
