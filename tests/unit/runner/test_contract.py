"""The runner contract: requests, results and atomic JSON writes."""

from __future__ import annotations

import dataclasses
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from peyto.runner.contract import (
    MAX_ERROR_CHARS,
    ContractError,
    ErrorInfo,
    Fold,
    RunRequest,
    RunResult,
    write_json_atomic,
)

ORIGIN = datetime(2026, 12, 8, tzinfo=UTC)
TARGETS = (datetime(2026, 12, 9, tzinfo=UTC), datetime(2026, 12, 10, tzinfo=UTC))


def _request(**overrides: Any) -> RunRequest:
    fields: dict[str, Any] = {
        "op": "folds",
        "role": "candidate",
        "run_key": "a" * 32,
        "model_identity": "inproc:ar_recursive==0.3.0",
        "plugin": "ar_recursive",
        "plugin_version": "0.3.0",
        "params": {"lags": 3},
        "seed": 7,
        "quantiles": (0.1, 0.5, 0.9),
        "budget": {"epochs": 2.0},
        "origin": ORIGIN,
        "targets": TARGETS,
        "steps_ahead": (1, 2),
        "tz": "Europe/Paris",
        "folds": (Fold(ORIGIN, TARGETS, (1, 2), datetime(2026, 11, 1, tzinfo=UTC)),),
        "artifact_id": "m:1:abc",
        "reuse": ("/runs/x/launches/y/out/folds",),
        "wall_seconds": 600,
    }
    fields.update(overrides)
    return RunRequest(**fields)


def test_request_roundtrip_preserves_every_field() -> None:
    request = _request()
    again = RunRequest.from_json(json.loads(json.dumps(request.to_json())))
    assert again == request


def test_request_rejects_unknown_major() -> None:
    document = _request().to_json()
    document["contract"] = "2.0"
    with pytest.raises(ContractError, match="unsupported"):
        RunRequest.from_json(document)


def test_request_ignores_unknown_keys_of_same_major() -> None:
    document = _request().to_json()
    document["contract"] = "1.7"
    document["something_new"] = {"a": 1}
    document["inputs"]["extra"] = 1
    assert RunRequest.from_json(document).plugin == "ar_recursive"


def test_request_missing_field_is_a_contract_error() -> None:
    document = _request().to_json()
    del document["plugin"]
    with pytest.raises(ContractError):
        RunRequest.from_json(document)


@pytest.mark.parametrize(
    "change",
    [
        {"run_key": "b" * 32},
        {"reuse": ("/elsewhere",)},
        {"wall_seconds": 5},
    ],
)
def test_fingerprint_payload_excludes_run_key_reuse_wall_launch(change: dict[str, Any]) -> None:
    base = _request()
    assert dataclasses.replace(base, **change).fingerprint_payload() == base.fingerprint_payload()


def test_fingerprint_payload_ignores_a_launch_id_key() -> None:
    document = _request().to_json()
    document["launch_id"] = "0" * 16
    again = RunRequest.from_json(document)
    assert again.fingerprint_payload() == _request().fingerprint_payload()


def test_fingerprint_payload_changes_with_params() -> None:
    base = _request()
    other = dataclasses.replace(base, params={"lags": 4})
    assert other.fingerprint_payload() != base.fingerprint_payload()


def test_result_error_message_truncated_to_2000() -> None:
    result = RunResult(
        op="fit",
        role="train",
        status="error",
        error=ErrorInfo("model", "ValueError", "x" * 5000),
    )
    document = result.to_json()
    assert len(document["error"]["message"]) == MAX_ERROR_CHARS
    assert RunResult.from_json(document) == result


def test_result_roundtrip() -> None:
    result = RunResult(
        op="folds",
        role="champion",
        status="ok",
        plugin={"name": "p", "version": "1"},
        outputs={"folds": ["f1", "f2"]},
        folds_done=("f1", "f2"),
        folds_reused=("f1",),
        environment={"python": "3.12"},
        elapsed_seconds=1.5,
    )
    assert RunResult.from_json(json.loads(json.dumps(result.to_json()))) == result


def test_write_json_atomic_writes_the_document(tmp_path: Path) -> None:
    target = tmp_path / "result.json"
    write_json_atomic(target, {"a": 1})
    assert json.loads(target.read_text()) == {"a": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["result.json"]


def test_write_json_atomic_leaves_nothing_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(src: Any, dst: Any) -> None:
        raise OSError("disk gone")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk gone"):
        write_json_atomic(tmp_path / "result.json", {"a": 1})
    assert list(tmp_path.iterdir()) == []
