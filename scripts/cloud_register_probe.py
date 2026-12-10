"""Register a tiny model through peyto's own MLflow registry and load it back.

Run inside a worker container (``docker compose exec -T worker-exp python -`` with this file on
stdin) by ``scripts/cloud_check.py``. The container has ``MLFLOW_TRACKING_URI`` and no storage
credentials, so a success proves artifacts travel through the MLflow server. Prints one line,
``registered <name> <version> <run id>``, on success.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from peyto.contracts import ArtifactManifest
from peyto.plugins.seasonal_naive import SeasonalNaive, SeasonalNaiveParams
from peyto.registry import RegistrationManifest, RegistrySettings, build_registry
from peyto.testing import make_inputs

__all__ = ["main"]

MODEL_NAME = "cloud-check-model"
SEASON_LENGTH = 5
CREDENTIAL_VARIABLES = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SHARED_CREDENTIALS_FILE")


def _manifest(run_id: str) -> RegistrationManifest:
    return RegistrationManifest(
        run_id=run_id,
        spec_name="cloud-check",
        spec_version=1,
        spec_hash="cloudcheck",
        plugin=SeasonalNaive.name,
        plugin_version=SeasonalNaive.version,
        feast_repo_sha="none",
        image_tag="cloud-check",
        params={"season_length": SEASON_LENGTH},
    )


def _save_model(directory: Path) -> ArtifactManifest:
    model = SeasonalNaive(SeasonalNaiveParams(season_length=SEASON_LENGTH))
    model.fit(make_inputs())
    return model.save(str(directory))


def main() -> int:
    """Register and reload a model; returns 0 on success."""
    present = [name for name in CREDENTIAL_VARIABLES if os.environ.get(name)]
    if present:
        print(f"unexpected storage credentials in this container: {present}", file=sys.stderr)
        return 1
    registry = build_registry(RegistrySettings.from_env())
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "model"
        artifact = _save_model(directory)
        run_id = f"cloudcheck-{os.getpid()}"
        version = registry.register(
            MODEL_NAME, str(directory), artifact, _manifest(run_id), {"rmse": 1.0}
        )
    registry.load(MODEL_NAME, version)  # the download goes through the server as well
    print(f"registered {MODEL_NAME} {version} {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
