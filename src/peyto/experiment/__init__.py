"""Notebook SDK: inspect entity frames, build inputs, backtest and register challengers.

Everything here reuses the worker's code paths (frame building, backtest, conformance), so a
notebook sees what production would see. Notebook registrations carry no backtest evidence:
promotion still needs a worker backtest.
"""

from peyto.experiment.backtest import LocalBacktest, backtest_local
from peyto.experiment.frames import build_inputs, entity_frame
from peyto.experiment.register import register

__all__ = ["LocalBacktest", "backtest_local", "build_inputs", "entity_frame", "register"]
