"""Register a notebook model as a challenger, without promotion evidence."""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path

from peyto.conformance import run_conformance
from peyto.contracts import Forecaster
from peyto.experiment._spec import SpecLike, resolve_spec
from peyto.registry import ModelRegistry, RegistrationManifest
from peyto.specs.store import config_hash, content_hash

__all__ = ["NOTEBOOK_SPEC_VERSION", "register"]

NOTEBOOK_SPEC_VERSION = 0  # the spec never went through the store: matches no backtest
FEAST_REPO_SHA_NONE = "none"
NOTEBOOK_IMAGE_TAG = "notebook"


def register(spec: SpecLike, model: Forecaster, *, registry: ModelRegistry) -> int:
    """Save ``model`` and register it as a new challenger version.

    Runs conformance on the model's class and tags the version ``source=notebook`` and
    ``conformance=passed|failed``. The version carries no ``backtest_run_id`` (and no
    ``backtest_state``), so the promotion gate fails ``backtest_exists`` until a worker backtest
    and train job produce evidence. The champion alias is never touched.

    Args:
        spec: Spec model, YAML path or YAML text; its name is the registered model name.
        model: A fitted forecaster.
        registry: Registry to write to (needs write access).

    Returns:
        The new version number.
    """
    resolved = resolve_spec(spec)
    cls = type(model)
    name = resolved.metadata.name
    passed = run_conformance(cls).ok
    manifest = RegistrationManifest(
        run_id=f"notebook-{uuid.uuid4()}",
        spec_name=name,
        spec_version=NOTEBOOK_SPEC_VERSION,
        spec_hash=content_hash(resolved).hex(),
        plugin=cls.name,
        plugin_version=cls.version,
        feast_repo_sha=FEAST_REPO_SHA_NONE,
        image_tag=NOTEBOOK_IMAGE_TAG,
        params=resolved.model.params,
    )
    with tempfile.TemporaryDirectory(prefix="peyto-notebook-") as tmp:
        out_dir = Path(tmp) / "model"
        artifact = model.save(str(out_dir))
        version = registry.register(name, str(out_dir), artifact, manifest, {})
    tags = {
        "source": "notebook",
        "conformance": "passed" if passed else "failed",
        "config_hash": config_hash(resolved),
    }
    for key, value in tags.items():
        registry.set_tag(name, version, key, value)
    return version
