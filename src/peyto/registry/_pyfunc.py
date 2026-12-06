"""Generic MLflow pyfunc wrapper; imports mlflow eagerly, so import it lazily."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mlflow.pyfunc.model import PythonModel

from peyto.contracts import Forecaster
from peyto.registry.filesystem import _artifact_from_json
from peyto.registry.loader import load_forecaster

__all__ = ["MANIFEST_KEY", "MODEL_DIR_KEY", "ForecasterPyFunc"]

MODEL_DIR_KEY = "model_dir"
MANIFEST_KEY = "artifact_manifest"


class ForecasterPyFunc(PythonModel):
    """Restores any peyto plugin from its saved directory.

    v0 serves through the registry port (``ModelRegistry.load``), not pyfunc ``predict``.
    """

    forecaster: Forecaster

    def load_context(self, context: Any) -> None:
        """Load the forecaster from ``context.artifacts``."""
        manifest = json.loads(Path(context.artifacts[MANIFEST_KEY]).read_text("utf-8"))
        self.forecaster = load_forecaster(
            context.artifacts[MODEL_DIR_KEY], _artifact_from_json(manifest)
        )

    def predict(self, context: Any, model_input: list[Any], params: Any = None) -> Any:
        """Not supported in v0."""
        raise NotImplementedError(
            "ForecasterPyFunc.predict is not supported in v0; load via ModelRegistry.load()"
        )
