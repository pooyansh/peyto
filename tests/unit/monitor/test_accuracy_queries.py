"""``accuracy_rows`` argument rules (the queries themselves are covered by the API tests)."""

from __future__ import annotations

from typing import Any, cast

import pytest

from peyto.monitor.queries import accuracy_rows


def test_after_with_newest_first_is_refused() -> None:
    with pytest.raises(ValueError, match="newest_first"):
        accuracy_rows(cast("Any", None), "s", "origin", newest_first=True, after=(1, "x"))
