import inspect
from collections.abc import Callable
from importlib.metadata import entry_points
from typing import Any

import pytest

# Deployment tooling runs on a developer machine and never reads service secrets (services never
# import it), so it does not resolve ``X_FILE`` / ``X_SECRET`` references. ``peyto-model`` builds
# model images on a developer machine or in CI and reads its API key from a file it is given.
TOOLING = {"peyto-deploy", "peyto-secrets", "peyto-model"}
# The model runner is the model's side of the executor contract: it runs with a bare environment
# (no connection strings, no secrets) and has nothing to resolve.
MODEL_SIDE = {"peyto-model-runner"}
SCRIPTS = sorted(
    ep.name
    for ep in entry_points(group="console_scripts")
    if ep.value.startswith("peyto.") and ep.name not in TOOLING | MODEL_SIDE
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
