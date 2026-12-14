"""clean_error: model-controlled text is made safe before it is stored."""

from __future__ import annotations

import pytest

from peyto.worker.errors import MAX_ERROR_CHARS, clean_error

LSEP, NBSP, RLO = chr(0x2028), chr(0xA0), chr(0x202E)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("plain text", "plain text"),
        ("line1\nline2\tcol", "line1\nline2\tcol"),
        ("a\x00b", "a?b"),
        ("\x1b[31mred\x1b[0m", "?[31mred?[0m"),
        (f"bidi {RLO}txt", "bidi ?txt"),
        (f"sep{LSEP}x", "sep?x"),
        (f"caf\u00e9{NBSP}ok", f"caf\u00e9{NBSP}ok"),
    ],
)
def test_clean_error_replaces_control_characters(raw: str, expected: str) -> None:
    assert clean_error(raw) == expected


def test_clean_error_caps_the_length_and_marks_the_cut() -> None:
    out = clean_error("x" * 10_000)
    assert len(out) == MAX_ERROR_CHARS and out.endswith("...")
    assert clean_error("x" * 10, limit=10) == "x" * 10
    assert clean_error("x" * 11, limit=10) == "x" * 7 + "..."
