"""Pure model operations: fit, incremental fit, predict and a batch of backtest folds.

Nothing here touches the database, the queue or the registry: the same code runs in the
worker's process (in-process executor) and in the model's own process (``peyto-model-runner``).
"""

from __future__ import annotations

import platform
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import pyarrow as pa

from peyto.contracts import ArtifactManifest, Forecaster, ForecastInputs, ForecastOutput
from peyto.registry.deps import capture_requirements
from peyto.registry.port import FetchedArtifact
from peyto.runner.contract import CONTRACT_VERSION, ContractError, RunRequest
from peyto.runner.tables import fold_fingerprint, slice_fold

__all__ = [
    "ARTIFACT_DIR",
    "OpError",
    "RunOutcome",
    "Workspace",
    "build_plugin",
    "conformance",
    "describe",
    "environment",
    "execute",
    "fit_model",
    "fold_fingerprints",
]

ARTIFACT_DIR = "artifact"
CATEGORY_PLUGIN = "plugin"
CATEGORY_INPUT = "input"
CATEGORY_MODEL = "model"
CATEGORY_OUTPUT = "output"


class OpError(Exception):
    """An operation failed; ``category`` says which side is to blame (see ``ExitCode``)."""

    def __init__(self, category: str, exc: BaseException) -> None:
        super().__init__(f"{type(exc).__name__}: {exc}")
        self.category = category
        self.exc = exc


@dataclass(frozen=True)
class Workspace:
    """Everything one run reads, and where it writes its artifact.

    Attributes:
        request: What to run.
        history: The history table (the full history for ``folds``).
        future: Future covariates, if any.
        static: Static covariates, if any.
        artifact: The parent or the version's artifact files (predict, incremental fit).
        loaded: An already restored forecaster; used instead of loading ``artifact``.
        out_dir: Where a fit saves its artifact (``<out_dir>/artifact``).
    """

    request: RunRequest
    history: pa.Table
    future: pa.Table | None = None
    static: pa.Table | None = None
    artifact: FetchedArtifact | None = None
    loaded: Forecaster | None = None
    out_dir: Path | None = None


@dataclass(frozen=True)
class RunOutcome:
    """What a run produced.

    Attributes:
        forecast: The forecast (predict).
        folds: One forecast table per computed fold, keyed by fold key, in fold order.
        fold_order: Keys of every fold in request order, reused ones included.
        folds_reused: Keys of the folds that were skipped because a result already existed.
        artifact_dir: Where the saved artifact is (fit, incremental fit).
        artifact: Its manifest.
        requirements: The environment's ``name==version`` list, when it was captured.
    """

    forecast: ForecastOutput | None = None
    folds: Mapping[str, pa.Table] = field(default_factory=dict)
    fold_order: tuple[str, ...] = ()
    folds_reused: tuple[str, ...] = ()
    artifact_dir: Path | None = None
    artifact: ArtifactManifest | None = None
    requirements: tuple[str, ...] | None = None


def build_plugin(cls: type[Forecaster], params: Mapping[str, Any]) -> Forecaster:
    """Instantiate ``cls`` with ``params`` validated by its ``params_schema``."""
    constructor: Any = cls
    instance: Forecaster = constructor(cls.params_schema.model_validate(dict(params)))
    return instance


def fit_model(
    cls: type[Forecaster],
    params: Mapping[str, Any],
    inputs: ForecastInputs,
    *,
    seed: int | None,
) -> Forecaster:
    """Build the plugin and fit it on ``inputs`` (unfitted when it needs no fit)."""
    model = build_plugin(cls, params)
    return model.fit(inputs, seed=seed) if cls.capabilities.requires_fit else model


def _classify(exc: Exception) -> str:
    """Input problems are ``ValueError`` (leakage and short history included); the rest is model."""
    return CATEGORY_INPUT if isinstance(exc, ValueError) else CATEGORY_MODEL


def _plugin_class(request: RunRequest, plugins: Mapping[str, type[Forecaster]]) -> type[Forecaster]:
    cls = plugins.get(request.plugin)
    if cls is None:
        raise OpError(CATEGORY_PLUGIN, LookupError(f"plugin {request.plugin!r} is not installed"))
    if cls.version != request.plugin_version:
        raise OpError(
            CATEGORY_PLUGIN,
            LookupError(
                f"plugin {request.plugin!r} is version {cls.version!r}, "
                f"the run needs {request.plugin_version!r}"
            ),
        )
    return cls


def _inputs(ws: Workspace) -> ForecastInputs:
    request = ws.request
    if request.origin is None:
        raise OpError(CATEGORY_INPUT, ContractError(f"{request.op} request has no origin"))
    try:
        return ForecastInputs(
            history=ws.history,
            origin=request.origin,
            targets=request.targets,
            steps_ahead=request.steps_ahead,
            tz=request.tz,
            future=ws.future,
            static=ws.static,
        )
    except Exception as exc:
        raise OpError(CATEGORY_INPUT, exc) from exc


def _restore(ws: Workspace, cls: type[Forecaster]) -> Forecaster:
    """The forecaster to predict or continue with: the loaded one, else from the artifact."""
    if ws.loaded is not None:
        return ws.loaded
    if ws.artifact is None:
        raise OpError(
            CATEGORY_INPUT, ContractError(f"{ws.request.op} needs an artifact or a loaded model")
        )
    if ws.artifact.manifest.plugin_version != cls.version:
        raise OpError(
            CATEGORY_PLUGIN,
            LookupError(
                f"artifact was saved by {cls.name} {ws.artifact.manifest.plugin_version}, "
                f"the image has {cls.version}"
            ),
        )
    try:
        return cls.load(str(ws.artifact.path), ws.artifact.manifest)
    except Exception as exc:
        raise OpError(CATEGORY_MODEL, exc) from exc


def _save(ws: Workspace, model: Forecaster) -> tuple[Path, ArtifactManifest]:
    if ws.out_dir is None:
        raise OpError(CATEGORY_INPUT, ContractError("a fit needs an out_dir"))
    directory = ws.out_dir / ARTIFACT_DIR
    try:
        return directory, model.save(str(directory))
    except Exception as exc:
        raise OpError(CATEGORY_MODEL, exc) from exc


def _run_fit(ws: Workspace, cls: type[Forecaster]) -> RunOutcome:
    inputs = _inputs(ws)
    try:
        model = fit_model(cls, ws.request.params, inputs, seed=ws.request.seed)
    except Exception as exc:
        raise OpError(_classify(exc), exc) from exc
    directory, manifest = _save(ws, model)
    return RunOutcome(artifact_dir=directory, artifact=manifest)


def _run_fit_incremental(ws: Workspace, cls: type[Forecaster]) -> RunOutcome:
    inputs = _inputs(ws)
    parent: Any = _restore(ws, cls)
    try:
        model: Forecaster = parent.fit_incremental(
            inputs, budget=dict(ws.request.budget), seed=ws.request.seed
        )
    except Exception as exc:
        raise OpError(_classify(exc), exc) from exc
    directory, manifest = _save(ws, model)
    return RunOutcome(artifact_dir=directory, artifact=manifest)


def _checked(output: Any, quantiles: tuple[float, ...]) -> ForecastOutput:
    """A plugin's output, re-validated against the contract."""
    if not isinstance(output, ForecastOutput):
        raise OpError(
            CATEGORY_OUTPUT, TypeError(f"predict returned {type(output).__name__}, not a forecast")
        )
    try:
        return ForecastOutput(output.table, quantiles)
    except ValueError as exc:
        raise OpError(CATEGORY_OUTPUT, exc) from exc


def _run_predict(ws: Workspace, cls: type[Forecaster]) -> RunOutcome:
    inputs = _inputs(ws)
    model = _restore(ws, cls)
    try:
        output = model.predict(inputs, quantiles=ws.request.quantiles)
    except Exception as exc:
        raise OpError(_classify(exc), exc) from exc
    return RunOutcome(forecast=_checked(output, ws.request.quantiles))


def fold_fingerprints(ws: Workspace) -> tuple[str, ...]:
    """The fingerprint of every fold of the request, in order."""
    return tuple(
        fold_fingerprint(slice_fold(ws.history, fold), fold, ws.request)
        for fold in ws.request.folds
    )


def _run_folds(
    ws: Workspace,
    cls: type[Forecaster],
    *,
    check: Callable[[], None] | None,
    skip: frozenset[str],
    on_fold: Callable[[str, pa.Table], None] | None,
    fingerprints: bool,
) -> RunOutcome:
    request = ws.request
    done: dict[str, pa.Table] = {}
    order: list[str] = []
    reused: list[str] = []
    for index, fold in enumerate(request.folds):
        if check is not None:
            check()
        sliced = slice_fold(ws.history, fold)
        key = fold_fingerprint(sliced, fold, request) if fingerprints else f"fold-{index}"
        order.append(key)
        if key in skip:
            reused.append(key)
            continue
        try:
            inputs = ForecastInputs(
                history=sliced,
                origin=fold.origin,
                targets=fold.targets,
                steps_ahead=fold.steps_ahead,
                tz=request.tz,
            )
            model = fit_model(cls, request.params, inputs, seed=request.seed)
            output = model.predict(inputs, quantiles=request.quantiles)
        except Exception as exc:
            raise OpError(_classify(exc), exc) from exc
        table = _checked(output, request.quantiles).table
        done[key] = table
        if on_fold is not None:
            on_fold(key, table)
    return RunOutcome(folds=done, fold_order=tuple(order), folds_reused=tuple(reused))


def execute(
    ws: Workspace,
    *,
    plugins: Mapping[str, type[Forecaster]],
    check: Callable[[], None] | None = None,
    skip: frozenset[str] = frozenset(),
    on_fold: Callable[[str, pa.Table], None] | None = None,
    capture_env: bool = True,
    fingerprints: bool = True,
) -> RunOutcome:
    """Run the request of ``ws``.

    Args:
        ws: The request and its inputs.
        plugins: Installed plugin classes by name.
        check: Called before each fold; whatever it raises aborts the run.
        skip: Fold fingerprints whose results already exist (``folds`` only).
        on_fold: Called with ``(key, table)`` right after each computed fold.
        capture_env: Record the installed requirements in the outcome (a fit's version carries
            them); the in-process caller leaves this off and registers from its own process.
        fingerprints: Key folds by fingerprint; off, they are keyed ``fold-<index>`` and no
            slice is hashed.

    Raises:
        OpError: With a category: ``plugin`` (missing or the wrong version), ``input``,
            ``model`` or ``output``.
    """
    request = ws.request
    cls = _plugin_class(request, plugins)
    if request.op == "fit":
        outcome = _run_fit(ws, cls)
    elif request.op == "fit_incremental":
        outcome = _run_fit_incremental(ws, cls)
    elif request.op == "predict":
        outcome = _run_predict(ws, cls)
    else:
        outcome = _run_folds(
            ws, cls, check=check, skip=skip, on_fold=on_fold, fingerprints=fingerprints
        )
    if capture_env and request.op in ("fit", "fit_incremental"):
        outcome = replace(outcome, requirements=capture_requirements())
    return outcome


def _peyto_version() -> str:
    try:
        return version("peyto")
    except PackageNotFoundError:
        return "unknown"


def environment(*, requirements: tuple[str, ...] | None = None) -> dict[str, Any]:
    """The runtime a result was produced in: python, runner version and (optionally) packages."""
    return {
        "python": platform.python_version(),
        "runner": f"peyto {_peyto_version()} contract {CONTRACT_VERSION}",
        "requirements": list(requirements) if requirements is not None else None,
    }


def describe(plugin_name: str, plugins: Mapping[str, type[Forecaster]]) -> dict[str, Any]:
    """What a catalog row needs to know about a plugin: capabilities, params schema, strategies.

    Raises:
        LookupError: If the plugin is not installed.
    """
    import dataclasses

    from peyto.retrain import supports_incremental

    cls = plugins.get(plugin_name)
    if cls is None:
        raise LookupError(f"plugin {plugin_name!r} is not installed")
    strategies = [str(s) for s in getattr(cls, "retrain_strategies", ("full",))]
    return {
        "name": cls.name,
        "version": cls.version,
        "capabilities": dataclasses.asdict(cls.capabilities),
        "params_schema": cls.params_schema.model_json_schema(),
        "retrain_strategies": strategies,
        "incremental": supports_incremental(cls),
        "contract": CONTRACT_VERSION,
        "python": platform.python_version(),
        "peyto_version": _peyto_version(),
    }


def conformance(plugin_cls: type[Forecaster]) -> dict[str, Any]:
    """The conformance report of ``plugin_cls`` as JSON-ready data."""
    from peyto.conformance import run_conformance

    report = run_conformance(plugin_cls)
    return {
        "plugin": report.plugin,
        "ok": report.ok,
        "passed": list(report.passed),
        "failed": dict(report.failed),
        "skipped": dict(report.skipped),
    }
