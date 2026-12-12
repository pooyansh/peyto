"""PluginInfo and PluginCatalog: installed plugins and image-provided ones."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import pytest

from peyto.contracts import Capabilities
from peyto.executor.port import ImageRef
from peyto.plugins.catalog import PluginCatalog, PluginInfo
from peyto.plugins.discovery import discover_plugins

CAPS = Capabilities(
    requires_fit=True,
    global_model=False,
    past_covariates=False,
    future_covariates=True,
    static_covariates=False,
    output="quantile",
    max_horizon=48,
)


def ref(char: str) -> str:
    return f"registry.example.com/peyto/models@sha256:{char * 64}"


def row(
    char: str,
    *,
    plugin: str = "needs_dep",
    version: str = "1.0.0",
    strategies: tuple[str, ...] = ("full",),
    contract: str = "1.0",
) -> tuple[Any, ...]:
    return (
        ref(char),
        plugin,
        version,
        CAPS.to_json(),
        {"type": "object"},
        list(strategies),
        contract,
        "passed",
    )


class FakeConn:
    def __init__(self, rows: list[tuple[Any, ...]], log: list[str]) -> None:
        self._rows = rows
        self._log = log

    def __enter__(self) -> FakeConn:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...] | None = None) -> FakeConn:
        self._log.append(sql)
        if params is not None:
            self._rows = [r for r in self._rows if r[0] == params[0]]
        return self

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None


def make_catalog(
    rows: list[tuple[Any, ...]], *, clock: Callable[[], float] = lambda: 0.0
) -> tuple[PluginCatalog, list[str]]:
    log: list[str] = []
    return PluginCatalog(lambda: FakeConn(rows, log), clock=clock), log  # type: ignore[arg-type]


def test_installed_infos_match_discover() -> None:
    catalog, _ = make_catalog([])
    infos = catalog.installed()
    plugins = discover_plugins()
    assert set(infos) == set(plugins)
    for name, cls in plugins.items():
        info = infos[name]
        assert (info.name, info.version, info.cls, info.image) == (name, cls.version, cls, None)
        assert info.capabilities == cls.capabilities
        assert info.params_schema == cls.params_schema.model_json_schema()
        assert info.conformance is None


def test_installed_info_by_name_and_exact_version() -> None:
    catalog, _ = make_catalog([])
    cls = discover_plugins()["seasonal_naive"]
    assert catalog.installed_info("seasonal_naive") is not None
    assert catalog.installed_info("seasonal_naive", cls.version) is not None
    assert catalog.installed_info("seasonal_naive", "99.0") is None
    assert catalog.installed_info("nope") is None


def test_image_infos_carry_the_row() -> None:
    catalog, _ = make_catalog([row("a")])
    (info,) = catalog.images()
    assert info.image == ImageRef.parse(ref("a"))
    assert (info.name, info.version, info.contract, info.conformance) == (
        "needs_dep",
        "1.0.0",
        "1.0",
        "passed",
    )
    assert info.cls is None
    assert info.capabilities == CAPS


def test_newest_image_in_range() -> None:
    rows = [row("c", version="2.0.0"), row("b", version="1.5.0"), row("a", version="1.0.0")]
    catalog, _ = make_catalog(rows)  # rows come newest first, as the query orders them
    newest = catalog.newest_image("needs_dep", ">=1.0,<2.0")
    assert newest is not None and newest.version == "1.5.0"
    assert catalog.newest_image("needs_dep", "")
    assert catalog.newest_image("needs_dep", ">=3") is None
    assert catalog.newest_image("other", "") is None


def test_retired_and_bad_contract_skipped() -> None:
    catalog, log = make_catalog([row("a", contract="2.0"), row("b"), row("c", contract="junk")])
    assert [str(i.image) for i in catalog.images()] == [ref("b")]
    assert "retired_at IS NULL" in log[0]


def test_image_lookup_active_only() -> None:
    catalog, log = make_catalog([row("a")])
    found = catalog.image(ref("a"))
    assert found is not None and found.name == "needs_dep"
    assert catalog.image(ImageRef.parse(ref("a"))) is not None
    assert catalog.image(ref("b")) is None
    assert all("retired_at IS NULL" in sql for sql in log)


@pytest.mark.parametrize(
    ("strategies", "expected"), [(("full",), False), (("full", "incremental"), True)]
)
def test_incremental_flag_from_strategies(strategies: tuple[str, ...], expected: bool) -> None:
    catalog, _ = make_catalog([row("a", strategies=strategies)])
    assert catalog.images()[0].incremental is expected


def test_capabilities_json_roundtrip() -> None:
    data = CAPS.to_json()
    assert Capabilities.from_json(data) == CAPS
    assert Capabilities.from_json({**data, "added_in_a_minor": 1}) == CAPS
    assert set(data) == {f.name for f in dataclasses.fields(Capabilities)}


def test_image_list_is_cached_for_the_ttl() -> None:
    now = [0.0]
    catalog, log = make_catalog([row("a")], clock=lambda: now[0])
    catalog.images()
    catalog.images("needs_dep")
    assert len(log) == 1
    now[0] = 61.0
    catalog.images()
    assert len(log) == 2


def test_plugin_info_from_class_marks_incremental() -> None:
    cls = discover_plugins()["seasonal_naive"]
    assert PluginInfo.from_class(cls).incremental is False
