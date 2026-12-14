"""The plugin lock, the lock hash, the image tag and the peyto compatibility check."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from peyto.images.lock import (
    Lock,
    LockError,
    TargetEnv,
    check_peyto_compat,
    image_tag,
    lock_hash,
    plugin_lock,
)
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.registry import depcheck

BASE = "sha256:" + "b" * 64


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    depcheck._reset_for_tests()
    yield
    depcheck._reset_for_tests()


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An extra import path that holds fake installed distributions."""
    path = tmp_path / "site"
    path.mkdir()
    monkeypatch.syspath_prepend(str(path))
    return path


def _install(
    site: Path,
    name: str,
    version: str,
    *,
    requires: tuple[str, ...] = (),
    direct_url: dict[str, object] | None = None,
    top_level: str | None = None,
) -> None:
    info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir()
    lines = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}"]
    lines += [f"Requires-Dist: {r}" for r in requires]
    (info / "METADATA").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (info / "top_level.txt").write_text((top_level or name.replace("-", "_")) + "\n")
    if direct_url is not None:
        (info / "direct_url.json").write_text(json.dumps(direct_url), encoding="utf-8")


def _plugin(module: str) -> type:
    return type("Plugin", (), {"__module__": module})


def test_lock_excludes_peyto_and_unrelated_dists(site: Path) -> None:
    _install(site, "peyto", "0.1.0")
    _install(site, "plug", "2.0.0", requires=("dep>=1", "peyto>=0.1"), top_level="plugmod")
    _install(site, "dep", "1.4.0", requires=("sub",))
    _install(site, "sub", "3.0.0")
    _install(site, "unrelated", "9.9.9")

    lock = plugin_lock(_plugin("plugmod"))

    assert lock.lines == ("dep==1.4.0", "plug==2.0.0", "sub==3.0.0")
    assert lock.local_dists == ()


def test_lock_hash_changes_with_base_digest_and_python() -> None:
    lock = Lock(lines=("dep==1.4.0",), local_dists=())
    first = lock_hash(lock, "3.12", BASE)

    assert first == lock_hash(lock, "3.12", BASE)
    assert first != lock_hash(lock, "3.12", "sha256:" + "c" * 64)
    assert first != lock_hash(lock, "3.13", BASE)
    assert first != lock_hash(Lock(("dep==1.4.1",), ()), "3.12", BASE)


def test_lock_hash_ignores_line_order() -> None:
    one = Lock(("a==1", "b==2"), ())
    two = Lock(("b==2", "a==1"), ())

    assert lock_hash(one, "3.12", BASE) == lock_hash(two, "3.12", BASE)


def test_editable_plugin_listed_as_local(site: Path, tmp_path: Path) -> None:
    source = tmp_path / "src-plug"
    source.mkdir()
    url = {"url": source.as_uri(), "dir_info": {"editable": True}}
    _install(site, "plug", "0.3.0", requires=("dep",), direct_url=url, top_level="plugmod")
    _install(site, "dep", "1.0.0")

    lock = plugin_lock(_plugin("plugmod"))

    assert lock.lines == ("dep==1.0.0", "plug==0.3.0")
    assert [(d.name, d.version, d.source, d.editable) for d in lock.local_dists] == [
        ("plug", "0.3.0", source, True)
    ]


def test_dependency_from_a_git_url_cannot_be_locked(site: Path) -> None:
    _install(site, "plug", "1.0.0", requires=("dep",), top_level="plugmod")
    _install(
        site,
        "dep",
        "1.0.0",
        direct_url={"url": "https://example.com/dep.git", "vcs_info": {"vcs": "git"}},
    )

    with pytest.raises(LockError, match="dep"):
        plugin_lock(_plugin("plugmod"))


def test_builtin_plugin_has_empty_lock() -> None:
    assert plugin_lock(SeasonalNaive) == Lock(lines=(), local_dists=())


def test_peyto_range_incompatible_with_base_fails(site: Path) -> None:
    _install(site, "plug", "1.0.0", requires=("peyto>=2,<3",))

    with pytest.raises(LockError, match="requires peyto"):
        check_peyto_compat("plug", "0.1.0")


def test_peyto_range_compatible_with_base_passes(site: Path) -> None:
    _install(site, "plug", "1.0.0", requires=("peyto>=0.1,<1",))

    check_peyto_compat("plug", "0.1.0")


def test_plugin_without_a_peyto_requirement_passes(site: Path) -> None:
    _install(site, "plug", "1.0.0")

    check_peyto_compat("plug", "0.1.0")


def test_image_tag_is_plugin_version_and_short_hash() -> None:
    tag = image_tag("needs_extra_dep", "1.0.0+local", "abcdef0123456789" * 4)

    assert tag == "needs_extra_dep-1.0.0-local-abcdef012345"


def test_markers_are_judged_for_the_linux_target_not_the_host(site: Path) -> None:
    _install(
        site,
        "plug",
        "1.0.0",
        requires=(
            "darwindep; sys_platform == 'darwin'",
            "linuxdep; sys_platform == 'linux'",
            "olddep; python_version < '3.9'",
            "newdep; python_full_version >= '3.12.1'",
        ),
        top_level="plugmod",
    )
    for name in ("darwindep", "linuxdep", "olddep", "newdep"):
        _install(site, name, "1.0.0")

    lock = plugin_lock(_plugin("plugmod"), TargetEnv(python_full_version="3.12.8"))

    assert lock.lines == ("linuxdep==1.0.0", "newdep==1.0.0", "plug==1.0.0")


def test_a_dependency_the_target_needs_but_this_environment_lacks_fails(site: Path) -> None:
    _install(
        site, "plug", "1.0.0", requires=("linuxonly; sys_platform == 'linux'",), top_level="plugmod"
    )

    with pytest.raises(LockError, match="linuxonly"):
        plugin_lock(_plugin("plugmod"), TargetEnv(python_full_version="3.12.8"))


def test_lock_hash_changes_with_the_build_format(monkeypatch: pytest.MonkeyPatch) -> None:
    from peyto.images import lock as lock_module

    lock = Lock(("dep==1.4.0",), ())
    before = lock_hash(lock, "3.12", BASE)
    monkeypatch.setattr(lock_module, "BUILD_FORMAT", lock_module.BUILD_FORMAT + 1)
    assert lock_hash(lock, "3.12", BASE) != before
