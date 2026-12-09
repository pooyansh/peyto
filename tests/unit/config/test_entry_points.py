import inspect
from collections.abc import Callable
from importlib.metadata import entry_points
from typing import Any

import pytest

SCRIPTS = sorted(
    ep.name for ep in entry_points(group="console_scripts") if ep.value.startswith("peyto.")
)


def test_the_expected_console_scripts_are_installed() -> None:
    assert "peyto-migrate" in SCRIPTS and "peyto-api" in SCRIPTS


@pytest.mark.parametrize("script", SCRIPTS)
def test_every_console_script_resolves_secrets_before_anything_else(
    script: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    (entry,) = [e for e in entry_points(group="console_scripts") if e.name == script]
    main: Callable[..., object] = entry.load()
    monkeypatch.setenv("PEYTO_X_FILE", str(tmp_path / "missing"))
    with pytest.raises(SystemExit) as err:
        main(*([[]] if inspect.signature(main).parameters else []))
    assert err.value.code == 2
    assert "PEYTO_X_FILE" in capsys.readouterr().err
