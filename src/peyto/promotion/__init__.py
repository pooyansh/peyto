"""Model promotion: the gate that decides whether a challenger may become champion."""

from peyto.promotion.gate import (
    BacktestEvidence,
    ChampionEvidence,
    Check,
    Evidence,
    GateConfig,
    GateResult,
    LoadableEvidence,
    evaluate,
)

__all__ = [
    "BacktestEvidence",
    "ChampionEvidence",
    "Check",
    "Evidence",
    "GateConfig",
    "GateResult",
    "LoadableEvidence",
    "evaluate",
]
