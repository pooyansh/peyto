"""ModelCache behaviour against a FilesystemRegistry with seasonal_naive."""

from __future__ import annotations

import itertools
import threading
from pathlib import Path

import pytest
from contract import make_manifest, save_model
from serve_fakes import make_grid, make_spec

from peyto.promotion.service import ALIAS_PREVIOUS
from peyto.registry import ALIAS_CHAMPION, FilesystemRegistry
from peyto.serve.models import LoadedModel, ModelCache, ServedSpec, VersionNotServed

SPEC = "spec_a"


class Env:
    def __init__(self, tmp_path: Path) -> None:
        self.registry = FilesystemRegistry(tmp_path / "reg")
        self.tmp_path = tmp_path
        self.loads: list[tuple[str, int]] = []

    def register(self, spec: str = SPEC, champion: bool = False) -> int:
        directory = self.tmp_path / f"m{len(list(self.tmp_path.iterdir()))}"
        _, artifact = save_model(directory)
        number = self.registry.register(spec, str(directory), artifact, make_manifest(), {})
        if champion:
            self.registry.set_alias(spec, ALIAS_CHAMPION, number)
        return number

    def promote(self, version: int, spec: str = SPEC) -> None:
        self.registry.set_alias(spec, ALIAS_CHAMPION, version)

    def cache(self, *specs: str, preload: dict[str, int] | None = None) -> ModelCache:
        from peyto.serve.models import registry_loader

        inner = registry_loader(self.registry)

        def loader(spec: str, version: int) -> LoadedModel:
            self.loads.append((spec, version))
            return inner(spec, version)

        return ModelCache(
            self.registry,
            specs or (SPEC,),
            lambda _: ServedSpec(1, make_spec(), make_grid()),
            loader=loader,
            preload=preload,
        )


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


def test_refresh_loads_champion(env: Env) -> None:
    v1 = env.register(champion=True)
    cache = env.cache()
    cache.refresh()
    got = cache.get(SPEC)
    assert got.version == v1
    assert got.plugin == "seasonal_naive"
    assert got.params == {"season_length": 5}
    assert cache.get(SPEC, v1) is got


def test_promotion_picked_up_and_previous_alias_kept(env: Env) -> None:
    v1 = env.register(champion=True)
    cache = env.cache()
    cache.refresh()
    v2 = env.register()
    cache.refresh()
    assert cache.get(SPEC).version == v1  # not promoted yet
    env.promote(v2)
    env.registry.set_alias(SPEC, ALIAS_PREVIOUS, v1)  # what the promotion service records
    cache.refresh()
    assert cache.get(SPEC).version == v2
    assert cache.get(SPEC, v1).version == v1
    cache.refresh()  # stays previous while champion is unchanged
    assert cache.versions(SPEC) == (v1, v2)
    assert env.loads.count((SPEC, v1)) == 1  # loaded versions are reused


def test_registry_previous_alias_wins(env: Env) -> None:
    v1, v2, v3 = env.register(), env.register(), env.register()
    env.promote(v3)
    env.registry.set_alias(SPEC, ALIAS_PREVIOUS, v2)
    cache = env.cache()
    cache.refresh()
    assert cache.versions(SPEC) == (v2, v3)
    with pytest.raises(VersionNotServed):
        cache.get(SPEC, v1)


def test_never_more_than_three_versions(env: Env) -> None:
    versions = [env.register() for _ in range(6)]
    env.promote(versions[0])
    cache = env.cache(preload={SPEC: versions[5]})
    cache.refresh()
    for before, v in itertools.pairwise(versions[:4]):
        env.registry.set_alias(SPEC, ALIAS_PREVIOUS, before)
        env.promote(v)
        cache.refresh()
        assert len(cache.versions(SPEC)) <= 3
    assert cache.versions(SPEC) == (versions[2], versions[3], versions[5])


def test_unloaded_version_raises_with_allowed_list(env: Env) -> None:
    v1 = env.register(champion=True)
    env.register()
    cache = env.cache()
    cache.refresh()
    with pytest.raises(VersionNotServed) as exc:
        cache.get(SPEC, 2)
    assert (exc.value.spec, exc.value.version, exc.value.allowed) == (SPEC, 2, (v1,))
    assert "[1]" in str(exc.value)


def test_unknown_spec_raises(env: Env) -> None:
    env.register(champion=True)
    cache = env.cache()
    cache.refresh()
    with pytest.raises(VersionNotServed) as exc:
        cache.get("nope")
    assert exc.value.allowed == ()


def test_failing_refresh_keeps_old_mapping(env: Env, caplog: pytest.LogCaptureFixture) -> None:
    v1 = env.register(champion=True)
    cache = env.cache()
    cache.refresh()
    v2 = env.register()
    env.promote(v2)
    (env.tmp_path / "reg" / SPEC / "versions" / str(v2) / "artifact.json").write_text("{broken")
    cache.refresh()
    assert cache.get(SPEC).version == v1
    assert cache.versions(SPEC) == (v1,)
    assert cache.ready()
    assert "refresh of spec" in caplog.text


def test_failing_registry_keeps_old_mapping(env: Env) -> None:
    v1 = env.register(champion=True)
    cache = env.cache()
    cache.refresh()

    def boom(*_: object, **__: object) -> None:
        raise OSError("registry down")

    env.registry.resolve = boom  # type: ignore[method-assign,assignment]
    cache.refresh()
    assert cache.get(SPEC).version == v1


def test_ready_semantics(env: Env) -> None:
    env.register("a", champion=True)
    env.register("b")  # no champion
    cache = env.cache("a", "b")
    assert not cache.ready()  # nothing loaded yet
    cache.refresh()
    assert not cache.ready()  # b has no champion
    env.promote(1, "b")
    cache.refresh()
    assert cache.ready()


def test_preload_honoured(env: Env) -> None:
    v1, v2 = env.register(champion=True), env.register()
    cache = env.cache(preload={SPEC: v2})
    cache.refresh()
    assert cache.get(SPEC).version == v1
    assert cache.get(SPEC, v2).version == v2


def test_concurrent_get_sees_consistent_snapshot(env: Env) -> None:
    versions = [env.register() for _ in range(4)]
    env.promote(versions[0])
    cache = env.cache()
    cache.refresh()
    stop = threading.Event()
    errors: list[str] = []

    def reader() -> None:
        while not stop.wait(0.0005):  # yield the GIL: a bare spin starves the refreshing thread
            try:
                champ = cache.get(SPEC)
                again = cache.get(SPEC, champ.version)
                if again.version != champ.version:
                    errors.append("mismatch")
            except VersionNotServed:
                # champion was swapped between the two gets; allowed only if still consistent
                pass

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    for v in versions[1:] * 3:
        env.promote(v)
        cache.refresh()
        assert cache.get(SPEC).version == v
    stop.set()
    for t in threads:
        t.join()
    assert errors == []


def test_start_stop_background_refresh(env: Env) -> None:
    v1 = env.register(champion=True)
    cache = env.cache()
    cache.start(0.02)
    try:
        assert cache.get(SPEC).version == v1
        v2 = env.register()
        env.promote(v2)
        done = threading.Event()
        for _ in range(200):
            if cache.get(SPEC).version == v2:
                done.set()
                break
            threading.Event().wait(0.02)
        assert done.is_set()
    finally:
        cache.stop()
    cache.stop()  # idempotent


def test_a_failing_preload_does_not_block_the_champion_or_ready(
    env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    v1 = env.register(champion=True)
    cache = env.cache(preload={SPEC: 99})  # no such version
    cache.refresh()
    assert cache.ready()
    assert cache.get(SPEC).version == v1
    assert cache.versions(SPEC) == (v1,)
    assert "99" in caplog.text


def test_a_deleted_previous_does_not_block_a_new_champion(env: Env) -> None:
    v1 = env.register(champion=True)
    v2 = env.register()
    v3 = env.register()
    (env.tmp_path / "reg" / SPEC / "versions" / str(v3) / "artifact.json").unlink()
    cache = env.cache()
    cache.refresh()
    env.promote(v2)
    env.registry.set_alias(SPEC, ALIAS_PREVIOUS, v3)  # its artifact is gone
    cache.refresh()
    assert cache.get(SPEC).version == v2
    assert cache.versions(SPEC) == (v2,)
    assert cache.ready()
    assert v1 not in cache.versions(SPEC)


def test_a_champion_that_cannot_load_keeps_the_old_state_even_with_good_extras(env: Env) -> None:
    v1 = env.register(champion=True)
    v2 = env.register()
    cache = env.cache(preload={SPEC: v1})
    cache.refresh()
    env.promote(v2)
    (env.tmp_path / "reg" / SPEC / "versions" / str(v2) / "artifact.json").write_text("{broken")
    cache.refresh()
    assert cache.get(SPEC).version == v1


def test_spec_version_is_published_together_with_its_models(env: Env) -> None:
    env.register(champion=True)
    version = [1]
    fail = [False]

    def spec_loader(name: str) -> ServedSpec:
        if fail[0]:
            raise OSError("db down")
        return ServedSpec(version[0], make_spec(), make_grid())

    cache = ModelCache(env.registry, (SPEC,), spec_loader)
    cache.refresh()
    assert cache.get_served(SPEC)[0].version == 1

    version[0] = 2
    v2 = env.register()
    env.promote(v2)
    cache.refresh()
    served, model = cache.get_served(SPEC)
    assert (served.version, model.version) == (2, v2)

    fail[0] = True  # a failing spec read keeps the whole previous pair
    env.promote(1)
    cache.refresh()
    served, model = cache.get_served(SPEC)
    assert (served.version, model.version) == (2, v2)


def test_get_served_rejects_a_spec_that_is_not_served(env: Env) -> None:
    from peyto.serve.models import UnknownSpec

    env.register(champion=True)
    cache = env.cache()
    cache.refresh()
    with pytest.raises(UnknownSpec):
        cache.get_served("other")


def test_a_spec_lister_serves_every_stored_spec_from_the_next_refresh(env: Env) -> None:
    env.register("a", champion=True)
    stored = ["a"]
    cache = ModelCache(
        env.registry,
        (),
        lambda _: ServedSpec(1, make_spec(), make_grid()),
        spec_lister=lambda: list(stored),
    )
    assert not cache.ready() and not cache.serves("a")
    cache.refresh()
    assert cache.ready() and cache.serves("a") and cache.get("a").version == 1
    env.register("b", champion=True)
    stored.append("b")
    assert not cache.serves("b")  # served only after the next refresh
    cache.refresh()
    assert cache.serves("b") and cache.get("b").version == 1


def test_a_stored_spec_without_a_champion_does_not_block_readiness_when_listing(
    env: Env,
) -> None:
    env.register("a")  # no champion
    cache = ModelCache(
        env.registry,
        (),
        lambda _: ServedSpec(1, make_spec(), make_grid()),
        spec_lister=lambda: ["a"],
    )
    cache.refresh()
    assert cache.ready()
    with pytest.raises(VersionNotServed):
        cache.get("a")


def test_a_failing_lister_keeps_the_previous_list(
    env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    env.register("a", champion=True)
    calls = {"n": 0}

    def lister() -> list[str]:
        calls["n"] += 1
        if calls["n"] > 1:
            raise OSError("db down")
        return ["a"]

    cache = ModelCache(
        env.registry,
        (),
        lambda _: ServedSpec(1, make_spec(), make_grid()),
        spec_lister=lister,
    )
    cache.refresh()
    cache.refresh()
    assert cache.serves("a") and cache.get("a").version == 1
    assert "cannot list the stored specs" in caplog.text


def test_not_ready_until_a_listing_has_succeeded(env: Env) -> None:
    env.register("a", champion=True)
    state = {"down": True}

    def lister() -> list[str]:
        if state["down"]:
            raise OSError("db down")
        return ["a"]

    cache = ModelCache(
        env.registry,
        (),
        lambda _: ServedSpec(1, make_spec(), make_grid()),
        spec_lister=lister,
    )
    cache.refresh()
    assert not cache.ready()
    state["down"] = False
    cache.refresh()
    assert cache.ready() and cache.serves("a")


def test_registry_loader_under_refuse_rejects_a_drifted_version(env: Env) -> None:
    import dataclasses

    from peyto.registry import DependencyMismatch, depcheck
    from peyto.serve.models import registry_loader

    depcheck._reset_for_tests()
    directory = env.tmp_path / "drifted"
    _, artifact = save_model(directory)
    manifest = dataclasses.replace(make_manifest(), requirements=("numpy==0.0.1",))
    version = env.registry.register(SPEC, str(directory), artifact, manifest, {})
    env.promote(version)
    with pytest.raises(DependencyMismatch, match=r"numpy 0\.0\.1→"):
        registry_loader(env.registry, "refuse")(SPEC, version)
    cache = ModelCache(
        env.registry,
        (SPEC,),
        lambda _: ServedSpec(1, make_spec(), make_grid()),
        loader=registry_loader(env.registry, "refuse"),
    )
    cache.refresh()
    with pytest.raises(VersionNotServed):
        cache.get(SPEC)
    assert registry_loader(env.registry, "warn")(SPEC, version).version == version


def test_refused_version_is_logged_once_without_traceback(
    env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    import dataclasses
    import logging

    from peyto.registry import depcheck
    from peyto.serve.models import registry_loader

    depcheck._reset_for_tests()
    directory = env.tmp_path / "drifted"
    _, artifact = save_model(directory)
    manifest = dataclasses.replace(make_manifest(), requirements=("numpy==0.0.1",))
    version = env.registry.register(SPEC, str(directory), artifact, manifest, {})
    env.promote(version)
    cache = ModelCache(
        env.registry,
        (SPEC,),
        lambda _: ServedSpec(1, make_spec(), make_grid()),
        loader=registry_loader(env.registry, "refuse"),
    )
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            cache.refresh()
    assert [r for r in caplog.records if r.exc_info] == []
    assert len([r for r in caplog.records if "numpy" in r.getMessage()]) == 1
