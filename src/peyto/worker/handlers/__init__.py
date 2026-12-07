"""Job handlers by kind."""

from __future__ import annotations

from peyto.worker.context import Handler
from peyto.worker.handlers.backtest import handle_backtest
from peyto.worker.handlers.materialize import handle_materialize

__all__ = ["HANDLERS"]

HANDLERS: dict[str, Handler] = {
    "backtest": handle_backtest,
    "materialize": handle_materialize,
}
