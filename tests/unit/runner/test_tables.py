"""Arrow IPC run tables and fingerprints."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc
import pytest

from peyto.contracts import TS_UTC
from peyto.runner.contract import ContractError, Fold, RunRequest
from peyto.runner.tables import (
    FUTURE_FILE,
    HISTORY_FILE,
    STATIC_FILE,
    fold_fingerprint,
    input_fingerprint,
    read_inputs,
    read_table,
    slice_fold,
    write_inputs,
    write_table,
)
from peyto.testing import history_table, make_inputs

DAY = timedelta(days=1)
START = datetime(2026, 1, 1, tzinfo=UTC)


def _request(inputs_origin: datetime, **overrides: object) -> RunRequest:
    fields: dict[str, object] = {
        "op": "folds",
        "role": "candidate",
        "run_key": "k" * 32,
        "model_identity": "inproc:x==1",
        "plugin": "x",
        "plugin_version": "1",
        "origin": inputs_origin,
    }
    fields.update(overrides)
    return RunRequest(**fields)  # type: ignore[arg-type]


def _history(n_days: int, *, last_value: float = 1.0) -> pa.Table:
    days = [START + i * DAY for i in range(n_days)]
    values = [float(i) for i in range(n_days - 1)] + [last_value]
    return history_table(["a"] * n_days, days, values)


def test_ipc_roundtrip_keeps_schema_exactly(tmp_path: Path) -> None:
    table = make_inputs(n_series=2, n_periods=8).history
    write_table(tmp_path / "t.arrow", table)
    back = read_table(tmp_path / "t.arrow")
    assert back.schema.equals(table.schema)
    assert back.equals(table)
    assert back.schema.field("ds").type == TS_UTC


def test_ipc_uses_zstd(tmp_path: Path) -> None:
    table = pa.table({"x": pa.array([i % 7 for i in range(20_000)], pa.int64())})
    write_table(tmp_path / "z.arrow", table)
    plain = pa.BufferOutputStream()
    with ipc.new_file(plain, table.schema) as writer:
        writer.write_table(table)
    assert (tmp_path / "z.arrow").stat().st_size < plain.tell() // 4


def test_inputs_roundtrip(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=2, n_periods=10, horizon=3, future_columns=("temp",))
    static = pa.table({"series_id": ["s0", "s1"], "size": [1.0, 2.0]})
    inputs = dataclasses.replace(inputs, static=static)
    write_inputs(tmp_path, inputs)
    request = _request(
        inputs.origin, targets=inputs.targets, steps_ahead=inputs.steps_ahead, tz=inputs.tz
    )
    back = read_inputs(tmp_path, request)
    assert back.history.equals(inputs.history)
    assert back.future is not None and back.future.equals(inputs.future)
    assert back.static is not None and back.static.equals(static)
    assert (back.origin, back.targets, back.steps_ahead, back.tz) == (
        inputs.origin,
        inputs.targets,
        inputs.steps_ahead,
        inputs.tz,
    )


def test_absent_future_and_static_stay_none(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=1, n_periods=6)
    write_inputs(tmp_path, inputs)
    request = _request(inputs.origin, targets=inputs.targets, steps_ahead=inputs.steps_ahead)
    back = read_inputs(tmp_path, request)
    assert back.future is None and back.static is None
    assert not (tmp_path / FUTURE_FILE).exists() and not (tmp_path / STATIC_FILE).exists()


def test_input_fingerprint_stable_and_order_independent(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=2, n_periods=8, future_columns=("temp",))
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()
    write_inputs(one, inputs)
    assert inputs.future is not None
    write_table(two / FUTURE_FILE, inputs.future)  # other write order
    write_table(two / HISTORY_FILE, inputs.history)
    assert input_fingerprint(one) == input_fingerprint(one) == input_fingerprint(two)


def test_input_fingerprint_changes_with_one_row(tmp_path: Path) -> None:
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()
    write_table(one / HISTORY_FILE, _history(10))
    write_table(two / HISTORY_FILE, _history(10, last_value=2.0))
    assert input_fingerprint(one) != input_fingerprint(two)


def test_input_fingerprint_refuses_symlinks(tmp_path: Path) -> None:
    real = tmp_path / "real.arrow"
    write_table(real, _history(4))
    (tmp_path / HISTORY_FILE).symlink_to(real)
    with pytest.raises(ContractError, match="symlink"):
        input_fingerprint(tmp_path)


def _fold(history: pa.Table, n: int) -> Fold:
    origin = START + (n - 1) * DAY
    return Fold(origin, (origin + DAY,), (1,), None)


def test_fold_fingerprint_same_slice_same_fp() -> None:
    short, long = _history(10), _history(14, last_value=99.0)
    fold = _fold(short, 8)
    request = _request(fold.origin)
    one = fold_fingerprint(slice_fold(short, fold), fold, request)
    two = fold_fingerprint(slice_fold(long, fold), fold, request)
    assert one == two  # rows after the origin do not matter


def test_fold_fingerprint_changes_with_slice() -> None:
    fold = _fold(_history(10), 8)
    request = _request(fold.origin)
    base = fold_fingerprint(slice_fold(_history(10), fold), fold, request)
    edited = _history(10)
    values = edited["y"].to_pylist()
    values[2] = 77.0
    edited = edited.set_column(2, "y", pa.array(values, pa.float64()))
    assert fold_fingerprint(slice_fold(edited, fold), fold, request) != base


@pytest.mark.parametrize(
    "change",
    [{"model_identity": "img:sha256:1"}, {"params": {"a": 1}}, {"seed": 3}, {"quantiles": (0.1,)}],
)
def test_fold_fingerprint_changes_with_model_identity_or_params(change: dict[str, object]) -> None:
    history = _history(10)
    fold = _fold(history, 8)
    sliced = slice_fold(history, fold)
    base = fold_fingerprint(sliced, fold, _request(fold.origin))
    other = fold_fingerprint(sliced, fold, _request(fold.origin, **change))
    assert other != base


def test_slice_fold_applies_history_start_and_origin() -> None:
    history = _history(10)
    fold = Fold(START + 6 * DAY, (START + 7 * DAY,), (1,), START + 3 * DAY)
    days = slice_fold(history, fold)["ds"].to_pylist()
    assert days[0] == START + 3 * DAY and days[-1] == START + 6 * DAY


def test_read_table_does_not_block_on_a_fifo(tmp_path: Path) -> None:
    import os
    import threading

    fifo = tmp_path / "t.arrow"
    os.mkfifo(fifo)
    caught: list[BaseException] = []

    def target() -> None:
        try:
            read_table(fifo)
        except ContractError as exc:
            caught.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(5)
    if thread.is_alive():
        os.close(os.open(fifo, os.O_RDWR))
        pytest.fail("read_table blocked on a FIFO")
    assert caught and "not a regular file" in str(caught[0])


def test_read_table_reports_a_truncated_file_as_a_contract_error(tmp_path: Path) -> None:
    good = tmp_path / "good.arrow"
    write_table(good, pa.table({"x": [1, 2, 3]}))
    bad = tmp_path / "bad.arrow"
    bad.write_bytes(good.read_bytes()[:-8])  # the footer is cut off
    with pytest.raises(ContractError, match="cannot read table"):
        read_table(bad)


def test_read_table_reports_garbage_as_a_contract_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.arrow"
    bad.write_bytes(b"not an arrow file at all" * 10)
    with pytest.raises(ContractError, match="cannot read table"):
        read_table(bad)
