"""Chain status derivation: precedence rules and the empty-chain guard (pure)."""

from __future__ import annotations

import pytest

from peyto.jobqueue.chains import derive_chain_status

# Precedence: failures beat cancellations beat running beat pending; SUCCEEDED
# only when every step succeeded.
CASES: list[tuple[list[str], str]] = [
    (["SUCCEEDED"], "SUCCEEDED"),
    (["SUCCEEDED", "SUCCEEDED"], "SUCCEEDED"),
    (["PENDING"], "PENDING"),
    (["PENDING", "SUCCEEDED"], "PENDING"),
    (["RUNNING"], "RUNNING"),
    (["RUNNING", "PENDING", "SUCCEEDED"], "RUNNING"),
    (["CANCELLED"], "CANCELLED"),
    (["CANCELLED", "PENDING", "SUCCEEDED"], "CANCELLED"),
    (["CANCELLED", "RUNNING"], "CANCELLED"),
    (["FAILED"], "FAILED"),
    (["UPSTREAM_FAILED"], "FAILED"),
    (["FAILED", "PENDING", "SUCCEEDED"], "FAILED"),
    (["FAILED", "CANCELLED", "RUNNING"], "FAILED"),
    (["UPSTREAM_FAILED", "CANCELLED"], "FAILED"),
    (["SUCCEEDED", "UPSTREAM_FAILED"], "FAILED"),
]


@pytest.mark.parametrize(("states", "expected"), CASES)
def test_derivation(states: list[str], expected: str) -> None:
    assert derive_chain_status(states) == expected


def test_order_does_not_matter() -> None:
    assert derive_chain_status(["RUNNING", "FAILED", "CANCELLED"]) == "FAILED"
    assert derive_chain_status(["CANCELLED", "RUNNING", "PENDING"]) == "CANCELLED"


def test_empty_chain_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        derive_chain_status([])
