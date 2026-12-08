"""Job handlers by kind."""

from __future__ import annotations

from peyto.worker.context import Handler
from peyto.worker.handlers.backtest import handle_backtest
from peyto.worker.handlers.evaluate import handle_evaluate
from peyto.worker.handlers.materialize import handle_materialize
from peyto.worker.handlers.predict import handle_predict
from peyto.worker.handlers.train import handle_train

__all__ = ["HANDLERS"]

HANDLERS: dict[str, Handler] = {
    "backtest": handle_backtest,
    "evaluate": handle_evaluate,
    "materialize": handle_materialize,
    "predict": handle_predict,
    "train": handle_train,
}
