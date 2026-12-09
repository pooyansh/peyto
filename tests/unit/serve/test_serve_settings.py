"""ServeSettings parsing."""

from __future__ import annotations

import pytest

from peyto.serve.settings import ServeSettings

BASE = {
    "PEYTO_SERVE_DSN": "postgresql://serve_role@h/db",
    "PEYTO_SERVE_SPECS": "a, b",
    "PEYTO_REGISTRY_ROOT": "/r",
}


def test_defaults() -> None:
    s = ServeSettings.from_env(BASE)
    assert s.dsn.startswith("postgresql://")
    assert s.specs == ("a", "b")
    assert s.preload == {}
    assert (s.max_series, s.refresh_seconds) == (100, 60.0)
    assert s.registry == "filesystem" and s.registry_root == "/r"


def test_a_star_serves_every_stored_spec() -> None:
    s = ServeSettings.from_env({**BASE, "PEYTO_SERVE_SPECS": " * "})
    assert s.serve_all and s.specs == ("*",)
    assert not ServeSettings.from_env(BASE).serve_all


def test_a_star_cannot_be_mixed_with_names() -> None:
    with pytest.raises(ValueError, match=r"\*"):
        ServeSettings.from_env({**BASE, "PEYTO_SERVE_SPECS": "a,*"})


def test_preload_is_accepted_for_any_spec_when_serving_all() -> None:
    s = ServeSettings.from_env({**BASE, "PEYTO_SERVE_SPECS": "*", "PEYTO_SERVE_PRELOAD": "x=2"})
    assert s.preload == {"x": 2}


def test_preload_and_overrides() -> None:
    env = {
        **BASE,
        "PEYTO_SERVE_PRELOAD": "a=7, b=3",
        "PEYTO_SERVE_MAX_SERIES": "5",
        "PEYTO_SERVE_REFRESH_SECONDS": "0.5",
    }
    s = ServeSettings.from_env(env)
    assert s.preload == {"a": 7, "b": 3}
    assert (s.max_series, s.refresh_seconds) == (5, 0.5)


@pytest.mark.parametrize(
    "change,match",
    [
        ({"PEYTO_SERVE_DSN": ""}, "PEYTO_SERVE_DSN"),
        ({"PEYTO_SERVE_SPECS": " , "}, "PEYTO_SERVE_SPECS"),
        ({"PEYTO_SERVE_PRELOAD": "a"}, "PEYTO_SERVE_PRELOAD"),
        ({"PEYTO_SERVE_PRELOAD": "a=x"}, "PEYTO_SERVE_PRELOAD"),
        ({"PEYTO_SERVE_PRELOAD": "a=0"}, "PEYTO_SERVE_PRELOAD"),
        ({"PEYTO_SERVE_PRELOAD": "z=1"}, "not in PEYTO_SERVE_SPECS"),
        ({"PEYTO_SERVE_PRELOAD": "a=1,a=2"}, "twice"),
        ({"PEYTO_SERVE_MAX_SERIES": "abc"}, "PEYTO_SERVE_MAX_SERIES"),
        ({"PEYTO_SERVE_MAX_SERIES": "0"}, "PEYTO_SERVE_MAX_SERIES"),
        ({"PEYTO_SERVE_REFRESH_SECONDS": "-1"}, "PEYTO_SERVE_REFRESH_SECONDS"),
        ({"PEYTO_SERVE_REFRESH_SECONDS": "soon"}, "PEYTO_SERVE_REFRESH_SECONDS"),
        ({"PEYTO_REGISTRY": "bogus"}, "registry"),
    ],
)
def test_bad_values_raise_value_error(change: dict[str, str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ServeSettings.from_env({**BASE, **change})
