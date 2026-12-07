"""Job handlers by kind."""

from __future__ import annotations

from peyto.worker.context import Handler
from peyto.worker.handlers.materialize import handle_materialize

__all__ = ["HANDLERS"]

HANDLERS: dict[str, Handler] = {"materialize": handle_materialize}
