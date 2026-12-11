"""``peyto-model-runner``: exit codes, a write-once result, wall time, SIGTERM and fold reuse."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Self

import pytest

from peyto.contracts import Capabilities, ForecastInputs
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.runner import main as runner_main
from peyto.runner.contract import ErrorInfo, Fold, RunRequest, RunResult
from peyto.runner.main import _Finish, _RunnerLog, run_dir
from peyto.runner.tables import write_inputs
from peyto.testing import make_inputs

LAUNCH = "0123456789abcdef"
QUANTILES = (0.1, 0.5, 0.9)
FITS: list[int] = []


class _Counting(SeasonalNaive):
    capabilities: ClassVar[Capabilities] = dataclasses.replace(
        SeasonalNaive.capabilities, requires_fit=True
    )

    def fit(self, inputs: ForecastInputs, *, seed: int | None = None) -> Self:
        FITS.append(1)
        return self


class _Raising(SeasonalNaive):
    capabilities: ClassVar[Capabilities] = dataclasses.replace(
        SeasonalNaive.capabilities, requires_fit=True
    )

    def fit(self, inputs: ForecastInputs, *, seed: int | None = None) -> Self:
        raise RuntimeError("boom")


class _Sleeping(SeasonalNaive):
    capabilities: ClassVar[Capabilities] = dataclasses.replace(
        SeasonalNaive.capabilities, requires_fit=True
    )

    def fit(self, inputs: ForecastInputs, *, seed: int | None = None) -> Self:
        time.sleep(1.5)
        return self


class _BadOutput(SeasonalNaive):
    def predict(self, inputs: ForecastInputs, *, quantiles: Any = (0.5,)) -> Any:
        return "not a forecast"


@pytest.fixture(autouse=True)
def _reset_fits() -> None:
    FITS.clear()


def _folds(inputs: ForecastInputs, n: int = 3) -> tuple[Fold, ...]:
    ds = sorted(set(inputs.history["ds"].to_pylist()))
    origins = ds[-n - 2 : -2]
    return tuple(Fold(o, tuple(ds[ds.index(o) + 1 : ds.index(o) + 3]), (1, 2)) for o in origins)


def _prepare(tmp_path: Path, op: str = "fit", **overrides: Any) -> tuple[Path, RunRequest]:
    inputs = make_inputs(n_series=2, n_periods=40)
    fields: dict[str, Any] = {
        "op": op,
        "role": "predict" if op == "predict" else "train",
        "run_key": "k" * 32,
        "model_identity": "inproc:seasonal_naive",
        "plugin": "seasonal_naive",
        "plugin_version": SeasonalNaive.version,
        "params": {"season_length": 5},
        "seed": 1,
        "quantiles": QUANTILES,
        "origin": inputs.origin,
        "targets": inputs.targets,
        "steps_ahead": inputs.steps_ahead,
        "tz": inputs.tz,
    }
    if op == "folds":
        fields["folds"] = _folds(inputs)
    fields.update(overrides)
    request = RunRequest(**fields)
    (tmp_path / "in").mkdir(parents=True)
    write_inputs(tmp_path / "in", inputs)
    (tmp_path / "in" / "request.json").write_text(json.dumps(request.to_json()))
    return tmp_path, request


def _out(directory: Path) -> Path:
    return directory / "launches" / LAUNCH / "out"


def _result(directory: Path) -> RunResult:
    return RunResult.from_json(json.loads((_out(directory) / "result.json").read_text()))


class _Exits:
    def __init__(self) -> None:
        self.codes: list[int] = []

    def __call__(self, code: int) -> None:
        self.codes.append(code)


def _run(directory: Path, plugins: dict[str, Any] | None = None) -> tuple[int, _Exits]:
    exits = _Exits()
    plugins = plugins if plugins is not None else {"seasonal_naive": SeasonalNaive}
    code = run_dir(directory, LAUNCH, plugins=plugins, exit_fn=exits)
    return code, exits


def test_run_fit_writes_result_last(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory, _ = _prepare(tmp_path)
    seen: dict[str, bool] = {}
    real = runner_main.write_json_atomic

    def spy(path: Path, data: Any) -> None:
        if path.name == "result.json":
            seen["manifest"] = (path.parent / "artifact_manifest.json").exists()
            seen["artifact"] = (path.parent / "artifact").is_dir()
        real(path, data)

    monkeypatch.setattr(runner_main, "write_json_atomic", spy)
    code, exits = _run(directory)
    assert code == 0 and exits.codes == [0]
    assert seen == {"manifest": True, "artifact": True}
    result = _result(directory)
    assert result.status == "ok" and result.artifact_manifest is not None
    assert result.environment["requirements"]
    assert (_out(directory) / "exit_code").read_text() == "0"


def test_run_predict_writes_forecast(tmp_path: Path) -> None:
    fit_dir, _ = _prepare(tmp_path / "fit")
    _run(fit_dir)
    directory, _ = _prepare(tmp_path / "predict", "predict", artifact_id="m:1:abc")
    artifact_in = directory / "in"
    (artifact_in / "artifact").symlink_to(_out(fit_dir) / "artifact")  # fixture only
    (artifact_in / "artifact_manifest.json").write_text(
        (_out(fit_dir) / "artifact_manifest.json").read_text()
    )
    code, _ = _run(directory)
    assert code == 0
    assert (_out(directory) / "forecast.arrow").is_file()
    assert _result(directory).outputs["forecast"] == "forecast.arrow"


def _no_request(tmp_path: Path) -> Path:
    tmp_path.mkdir(exist_ok=True)
    return tmp_path


def _unsupported_contract(tmp_path: Path) -> Path:
    directory, request = _prepare(tmp_path)
    document = request.to_json()
    document["contract"] = "2.0"
    (directory / "in" / "request.json").write_text(json.dumps(document))
    return directory


def _wrong_version(tmp_path: Path) -> Path:
    return _prepare(tmp_path, plugin_version="9.9.9")[0]


def _leaky(tmp_path: Path) -> Path:
    inputs = make_inputs(n_series=1, n_periods=10)
    early = inputs.history["ds"].to_pylist()[2]
    return _prepare(tmp_path, origin=early, targets=(early.replace(day=early.day + 1),))[0]


def _model_raises(tmp_path: Path) -> Path:
    return _prepare(tmp_path)[0]


def _bad_output(tmp_path: Path) -> Path:
    return _prepare(tmp_path, "predict")[0]


@pytest.mark.parametrize(
    ("build", "plugins", "expected", "category"),
    [
        (_no_request, None, 2, "bad_request"),
        (_unsupported_contract, None, 2, "bad_request"),
        (_wrong_version, None, 3, "plugin"),
        (_leaky, None, 4, "input"),
        (_model_raises, {"seasonal_naive": _Raising}, 5, "model"),
        (_bad_output, {"seasonal_naive": _BadOutput}, 6, "output"),
    ],
)
def test_run_exit_codes(
    tmp_path: Path,
    build: Callable[[Path], Path],
    plugins: dict[str, Any] | None,
    expected: int,
    category: str,
) -> None:
    directory = build(tmp_path / "run")
    if plugins is not None and _BadOutput in plugins.values():
        # the predict op needs a loaded model: give it an artifact from a real fit first
        fit_dir, _ = _prepare(tmp_path / "fit")
        _run(fit_dir)
        (directory / "in" / "artifact").symlink_to(_out(fit_dir) / "artifact")
        (directory / "in" / "artifact_manifest.json").write_text(
            (_out(fit_dir) / "artifact_manifest.json").read_text()
        )
    code, exits = _run(directory, plugins)
    assert code == expected and exits.codes == [expected]
    result = _result(directory)
    assert result.status == "error" and result.error is not None
    assert result.error.category == category


def test_wall_time_exits_7_with_result(tmp_path: Path) -> None:
    directory, _ = _prepare(tmp_path, wall_seconds=1)
    code, exits = _run(directory, {"seasonal_naive": _Sleeping})
    assert code == 7
    assert exits.codes == [7]  # the success path finishing later did not exit again
    result = _result(directory)
    assert result.error is not None and result.error.category == "timeout"
    assert "timed out" in result.error.message


def test_finish_is_write_once(tmp_path: Path) -> None:
    out = tmp_path
    exits = _Exits()
    finish = _Finish(out, exits, _RunnerLog(out / "runner.log"))
    barrier = threading.Barrier(2)
    won: list[bool] = []

    def attempt(name: str, code: int) -> None:
        barrier.wait()
        result = RunResult(
            op="fit",
            role="train",
            status="error",
            error=ErrorInfo("timeout", "TimeoutError", name),
        )
        won.append(finish.complete(result, code))

    threads = [
        threading.Thread(target=attempt, args=("timer", 7)),
        threading.Thread(target=attempt, args=("success", 0)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(won) == [False, True]
    assert len(exits.codes) == 1
    written = json.loads((out / "result.json").read_text())
    assert written["error"]["message"] == {7: "timer", 0: "success"}[exits.codes[0]]
    assert (out / "exit_code").read_text() == str(exits.codes[0])


SLEEPER = textwrap.dedent(
    """
    import dataclasses, sys, time
    from pathlib import Path
    from typing import ClassVar
    from peyto.contracts import Capabilities
    from peyto.plugins.seasonal_naive import SeasonalNaive
    from peyto.runner.main import run_dir

    class Sleeper(SeasonalNaive):
        capabilities: ClassVar[Capabilities] = dataclasses.replace(
            SeasonalNaive.capabilities, requires_fit=True
        )
        def fit(self, inputs, *, seed=None):
            time.sleep(60)
            return self

    run_dir(Path(sys.argv[1]), sys.argv[2], plugins={"seasonal_naive": Sleeper})
    """
)


def test_sigterm_writes_terminated_result(tmp_path: Path) -> None:
    directory, _ = _prepare(tmp_path / "run")
    script = tmp_path / "sleeper.py"
    script.write_text(SLEEPER)
    child = subprocess.Popen([sys.executable, str(script), str(directory), LAUNCH])
    log = _out(directory) / "runner.log"
    deadline = time.monotonic() + 60
    while not (log.exists() and "start" in log.read_text()):
        assert time.monotonic() < deadline and child.poll() is None, "runner did not start"
        time.sleep(0.2)
    time.sleep(1.0)  # let the fit begin
    child.terminate()
    assert child.wait(timeout=30) == 143
    result = _result(directory)
    assert result.error is not None and result.error.category == "terminated"
    assert (_out(directory) / "exit_code").read_text() == "143"


def test_folds_reuse_by_fingerprint(tmp_path: Path) -> None:
    directory, _ = _prepare(tmp_path / "run", "folds")
    plugins = {"seasonal_naive": _Counting}
    code, _ = _run(directory, plugins)
    assert code == 0 and len(FITS) == 3
    first = _result(directory)
    assert len(first.folds_done) == 3 and not first.folds_reused
    first_folds = _out(directory) / "folds"

    # A second launch of the same run, told where the first launch left its folds.
    request_path = directory / "in" / "request.json"
    document = json.loads(request_path.read_text())
    document["reuse"] = [str(first_folds)]
    request_path.write_text(json.dumps(document))
    FITS.clear()
    exits = _Exits()
    assert run_dir(directory, "fedcba9876543210", plugins=plugins, exit_fn=exits) == 0
    assert FITS == []  # nothing was refitted
    second = RunResult.from_json(
        json.loads(
            (directory / "launches" / "fedcba9876543210" / "out" / "result.json").read_text()
        )
    )
    assert second.folds_reused == first.folds_done and second.folds_done == ()
    again = directory / "launches" / "fedcba9876543210" / "out" / "folds"
    assert sorted(p.name for p in again.glob("*.arrow")) == sorted(
        p.name for p in first_folds.glob("*.arrow")
    )
    assert second.outputs["folds"] == first.outputs["folds"]


def test_folds_reuse_ignores_a_file_with_the_wrong_schema(tmp_path: Path) -> None:
    import pyarrow as pa

    from peyto.runner.tables import write_table

    directory, _ = _prepare(tmp_path / "run", "folds")
    plugins = {"seasonal_naive": _Counting}
    _run(directory, plugins)
    keys = _result(directory).folds_done
    stale = tmp_path / "stale"
    stale.mkdir()
    write_table(stale / f"{keys[0]}.arrow", pa.table({"x": [1]}))
    request_path = directory / "in" / "request.json"
    document = json.loads(request_path.read_text())
    document["reuse"] = [str(stale)]
    request_path.write_text(json.dumps(document))
    FITS.clear()
    run_dir(directory, "fedcba9876543210", plugins=plugins, exit_fn=_Exits())
    assert len(FITS) == 3


def test_describe_requires_plugin_when_ambiguous(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class One(SeasonalNaive):
        name: ClassVar[str] = "one"

    class Two(SeasonalNaive):
        name: ClassVar[str] = "two"

    plugins: dict[str, Any] = {"seasonal_naive": SeasonalNaive, "one": One, "two": Two}
    monkeypatch.setattr(runner_main, "discover_plugins", lambda: plugins)
    assert runner_main.main(["describe"]) == 2
    assert "--plugin" in capsys.readouterr().err
    assert runner_main.main(["describe", "--plugin", "one"]) == 0
    assert json.loads(capsys.readouterr().out)["name"] == "one"


def test_describe_picks_the_only_external_plugin(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class One(SeasonalNaive):
        name: ClassVar[str] = "one"

    monkeypatch.setattr(
        runner_main, "discover_plugins", lambda: {"seasonal_naive": SeasonalNaive, "one": One}
    )
    assert runner_main.main(["describe"]) == 0
    assert json.loads(capsys.readouterr().out)["name"] == "one"


def test_conformance_exit_code_follows_the_report(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(runner_main, "discover_plugins", lambda: {"seasonal_naive": SeasonalNaive})
    assert runner_main.main(["conformance", "--plugin", "seasonal_naive"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_runner_log_never_contains_env_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PEYTO_APP_DSN", "postgresql://u:hunter2pw@db/x")
    directory, _ = _prepare(tmp_path, params={"season_length": 5, "note": "requestsecret"})
    _run(directory, {"seasonal_naive": _Raising})
    log = (_out(directory) / "runner.log").read_text()
    assert "start" in log
    assert "hunter2pw" not in log and "requestsecret" not in log and "boom" not in log
