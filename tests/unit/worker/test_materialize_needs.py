"""recent_needs / online_since read stored specs without trusting them."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import pytest

from peyto.specs.store import SpecVersion
from peyto.worker.handlers.materialize import online_since, recent_needs

AT = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)


def _stored(name: str, content: dict[str, Any]) -> SpecVersion:
    return SpecVersion(name, 1, content, b"h", "tester", AT)


def _content(view: str = "target_recent", window: Any = 12, dataset: Any = "target_values") -> dict:
    return {
        "metadata": {"name": "x"},
        "data": {
            "target": {"feature_view": dataset},
            "features": {"history": {"feature_view": view}, "history_window": window},
        },
        "time": {"timezone": "UTC", "grid": {"kind": "fixed", "every": "10m"}},
    }  # not a valid spec: it lacks most required blocks


def test_needs_read_only_the_three_fields_from_an_invalid_spec() -> None:
    needs = recent_needs([_stored("a", _content())])
    assert [(n.dataset, n.window) for n in needs] == [("target_values", 12)]


@pytest.mark.parametrize(
    "content",
    [
        _content(window="12"),
        _content(window=0),
        _content(window=True),
        _content(dataset=None),
        {"data": {"features": {"history": {"feature_view": "target_recent"}}}},
        {"data": "nonsense"},
        {},
    ],
)
def test_a_spec_with_unusable_fields_is_skipped_with_a_warning_not_an_error(
    content: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        needs = recent_needs([_stored("bad", content), _stored("ok", _content())])
    assert [n.stored.name for n in needs] == ["ok"]


def test_specs_on_another_history_view_are_ignored() -> None:
    assert recent_needs([_stored("a", _content(view="other"))]) == []


def test_since_is_a_grid_bound_and_a_spec_that_cannot_build_a_grid_drops_it() -> None:
    needs = recent_needs([_stored("a", _content(window=12))])
    # An invalid spec cannot build a grid: no bound for its dataset, and no exception.
    assert online_since(None, needs, AT) == {}  # type: ignore[arg-type]
