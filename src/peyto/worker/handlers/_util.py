"""Small helpers shared by the job handlers."""

from __future__ import annotations

import math
from collections.abc import Mapping

__all__ = ["finite_metrics"]


def finite_metrics(metrics: Mapping[str, float]) -> dict[str, float]:
    """Drop NaN and infinite values (not representable as JSON)."""
    return {k: float(v) for k, v in metrics.items() if math.isfinite(v)}
