"""FireState: a best-effort last-fired file."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from peyto.scheduler.state import FireState

AT = datetime(2026, 12, 7, 13, 0, tzinfo=UTC)


def test_state_round_trips_through_the_file(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "state.json"
    state = FireState(path)
    state.advance(("s", "daily"), AT)
    state.advance(("s", "eval"), AT + timedelta(hours=1))
    state.save()
    assert FireState(path).last_fired == {
        ("s", "daily"): AT,
        ("s", "eval"): AT + timedelta(hours=1),
    }


def test_advance_never_moves_a_rule_backwards() -> None:
    state = FireState()
    state.advance(("s", "r"), AT)
    state.advance(("s", "r"), AT - timedelta(hours=1))
    assert state.last_fired[("s", "r")] == AT


def test_a_corrupt_file_is_an_empty_state(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text("{not json")
    assert FireState(path).last_fired == {}
    path.write_text('{"s": ["a"]}')
    assert FireState(path).last_fired == {}


def test_save_failure_is_swallowed(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("")
    state = FireState(blocker / "state.json")  # the parent is a file
    state.advance(("s", "r"), AT)
    state.save()  # must not raise


def test_state_is_written_as_a_flat_list(tmp_path: Path) -> None:
    import json

    path = tmp_path / "state.json"
    state = FireState(path)
    state.advance(("s", "r"), AT)
    state.save()
    assert json.loads(path.read_text()) == [["s", "r", AT.isoformat()]]


def test_the_earlier_nested_format_is_still_read(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text('{"s": {"r": "2026-12-07T13:00:00+00:00"}}')
    assert FireState(path).last_fired == {("s", "r"): AT}
