"""Register a notebook model as a challenger, without promotion evidence."""

from __future__ import annotations

import tempfile
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from peyto.conformance import run_conformance
from peyto.contracts import Forecaster
from peyto.experiment._spec import SpecLike, resolve_spec
from peyto.experiment.backtest import with_params
from peyto.registry import ModelRegistry, RegistrationManifest
from peyto.specs.store import config_hash, content_hash

__all__ = ["NOTEBOOK_SPEC_VERSION", "register"]

NOTEBOOK_SPEC_VERSION = 0  # the spec never went through the store: matches no backtest
FEAST_REPO_SHA_NONE = "none"
NOTEBOOK_IMAGE_TAG = "notebook"


def _built_with(model: Forecaster) -> Mapping[str, Any] | None:
    """The params a plugin instance was built with: its pydantic ``params`` attribute, if any."""
    params = getattr(model, "params", None)
    return params.model_dump(mode="json") if isinstance(params, BaseModel) else None


def register(
    spec: SpecLike,
    model: Forecaster,
    *,
    registry: ModelRegistry,
    params: Mapping[str, Any] | None = None,
) -> int:
    """Save ``model`` and register it as a new challenger version.

    Runs conformance on the model's class and tags the version ``source=notebook`` and
    ``conformance=passed|failed``. The version carries no ``backtest_run_id`` (and no
    ``backtest_state``), so the promotion gate fails ``backtest_exists`` until a worker backtest
    and train job produce evidence. The champion alias is never touched.

    Args:
        spec: Spec model, YAML path or YAML text; its name is the registered model name.
        model: A fitted forecaster.
        registry: Registry to write to (needs write access).
        params: Model params merged over ``spec.model.params`` (as in :func:`backtest_local`),
            recorded in the manifest and in the ``config_hash`` tag. Defaults to the params the
            model was built with when it exposes them as a pydantic ``params`` attribute, so the
            record matches the fitted model; pass them explicitly to override that.

    Returns:
        The new version number.
    """
    given = resolve_spec(spec)
    resolved = with_params(given, params if params is not None else _built_with(model))
    cls = type(model)
    name = resolved.metadata.name
    passed = run_conformance(cls).ok
    manifest = RegistrationManifest(
        run_id=f"notebook-{uuid.uuid4()}",
        spec_name=name,
        spec_version=NOTEBOOK_SPEC_VERSION,
        spec_hash=content_hash(given).hex(),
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
