"""The façade the handlers call to fit, predict and score folds: model runs go to the executor.

A handler never touches the plugin directly. It describes a model with a ``ModelRef`` and the
data it already read, and ``modelops`` builds the run request, hands it to the worker's executor
and gives back validated results. With the in-process executor (the default) this is a direct
call, and a plugin's own exception reaches the caller as if it had called the plugin itself.
With a file-based executor the run goes through the run directory contract, the handle is
recorded in the attempt's run manifest, and the wait keeps the lease alive.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import logging
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
import pyarrow as pa

from peyto.contracts import ArtifactManifest, Forecaster, ForecastInputs, ForecastOutput
from peyto.executor import CONTAINER_BACKENDS, is_detachable
from peyto.executor.inprocess import InProcessExecutor
from peyto.executor.port import (
    DEFAULT_PROFILE,
    LAUNCH_ID_PATTERN,
    Detached,
    Executor,
    ExecutorError,
    ExecutorUnavailable,
    ImageRef,
    InvalidRunHandle,
    PreparedRun,
    ResourceProfile,
    RunFailed,
    RunHandle,
    wait_for,
)
from peyto.executor.rundir import (
    materialize,
    new_launch_id,
    run_dir_for,
    runs_root_for,
    stage_inputs,
)
from peyto.jobqueue.client import Lease, LeaseLost, QueueClient
from peyto.jobqueue.lease import LeaseKeeper
from peyto.placement import Placement
from peyto.registry.loader import PluginNotInstalled
from peyto.registry.port import FetchedArtifact
from peyto.runner.contract import Fold, Op, Role, RunRequest, canonical_json, format_ts
from peyto.runner.ops import RunOutcome, Workspace
from peyto.specs.model import ForecastSpec
from peyto.worker.context import WorkerContext
from peyto.worker.specs import profile_for

__all__ = [
    "AttemptRuns",
    "FitResult",
    "ModelRef",
    "compute_run_key",
    "fit",
    "fit_incremental",
    "folds",
    "inputs_as_of",
    "placed_ref",
    "predict",
    "profile_of",
    "version_ref",
]

log = logging.getLogger(__name__)

RUN_KEY_CHARS = 32
_LAUNCH_ID = re.compile(LAUNCH_ID_PATTERN)
ENDED_STATES = frozenset({"CANCELLED", "FAILED", "SUCCEEDED", "UPSTREAM_FAILED"})
DEFAULT_QUANTILES = (0.5,)
FIT_ROLES = frozenset({"train", "candidate"})  # the roles whose image is the chain's fit image


@dataclass(frozen=True)
class ModelRef:
    """Which model a run uses.

    Attributes:
        plugin: Plugin name.
        plugin_version: Exact plugin version.
        params: Model params (a fit builds the plugin with them).
        image: The model image to run in; ``None`` runs in this deployment's environment.
        artifact: The version's artifact files, for file-based executors (predict, incremental).
        loaded: An already restored forecaster, for the in-process executor.
        cls: The installed plugin class the caller already resolved, for the in-process executor;
            without it the installed plugins are discovered.
        profile: The resource limits of a file-based run (the spec's ``model.compute``).
    """

    plugin: str
    plugin_version: str
    params: Mapping[str, Any]
    image: ImageRef | None = None
    artifact: FetchedArtifact | None = None
    loaded: Forecaster | None = None
    cls: type[Forecaster] | None = None
    profile: ResourceProfile = DEFAULT_PROFILE


def _nothing() -> None:
    return None


@dataclass(frozen=True)
class FitResult:
    """A fitted model saved as files, ready to register.

    Attributes:
        artifact_dir: Where the artifact files are.
        manifest: Its manifest.
        requirements: The environment the model was fitted in, when the run captured it;
            ``None`` means the registering process's own environment.
        image: The image the fit ran in, if any.
        python: The Python version the fit ran under, when the run reported it.
        discard: Releases the run's files once the artifact has been registered.
    """

    artifact_dir: Path
    manifest: ArtifactManifest
    requirements: tuple[str, ...] | None
    image: ImageRef | None
    discard: Callable[[], None] = field(default=_nothing)
    python: str | None = None


@dataclass
class AttemptRuns:
    """The executor block of one attempt's run manifest: the handles of its runs.

    The SQL manifest merge is top-level, so every change writes the whole block.
    """

    job_id: UUID
    attempt: int
    fit_image: str | None = None
    inputs_as_of: str | None = None
    runs: dict[str, dict[str, Any]] = field(default_factory=dict)

    def block(self) -> dict[str, Any]:
        """The block as recorded under ``manifest.executor``."""
        return {
            "fit_image": self.fit_image,
            "inputs_as_of": self.inputs_as_of,
            "runs": {key: dict(run) for key, run in self.runs.items()},
        }


_ATTEMPT: contextvars.ContextVar[AttemptRuns | None] = contextvars.ContextVar(
    "peyto_attempt_runs", default=None
)


def _attempt_runs(lease: Lease) -> AttemptRuns:
    current = _ATTEMPT.get()
    if current is None or (current.job_id, current.attempt) != (lease.job.id, lease.attempt):
        current = AttemptRuns(lease.job.id, lease.attempt)
        _ATTEMPT.set(current)
    return current


def compute_run_key(job_id: UUID | str, role: Role, fingerprint: str) -> str:
    """``sha256(job, role, fingerprint)[:32]``: stable across attempts and launches.

    The role keeps the candidate and the champion of one backtest apart even when their plugin,
    params and image are equal.
    """
    digest = hashlib.sha256(canonical_json([str(job_id), role, fingerprint]))
    return digest.hexdigest()[:RUN_KEY_CHARS]


def _fingerprint(
    request: RunRequest, input_fp: str, image: ImageRef | None, profile: ResourceProfile
) -> str:
    """Identity of a run: the request, the inputs, the artifact id, the image and the profile."""
    digest = hashlib.sha256(request.fingerprint_payload())
    digest.update(
        canonical_json(
            {
                "inputs": input_fp,
                "artifact_id": request.artifact_id,
                "image": None if image is None else str(image),
                "profile": [profile.name, profile.cpu, profile.memory_mib, profile.gpu],
            }
        )
    )
    return digest.hexdigest()


def _identity(ref: ModelRef) -> str:
    if ref.image is not None:
        return f"img:sha256:{ref.image.digest}"
    return f"inproc:{ref.plugin}=={ref.plugin_version}"


def _request(
    ref: ModelRef,
    op: Op,
    role: Role,
    *,
    seed: int | None,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    budget: Mapping[str, float] | None = None,
    inputs: ForecastInputs | None = None,
    tz: str = "UTC",
    folds: tuple[Fold, ...] = (),
) -> RunRequest:
    return RunRequest(
        op=op,
        role=role,
        run_key="",
        model_identity=_identity(ref),
        plugin=ref.plugin,
        plugin_version=ref.plugin_version,
        params=dict(ref.params),
        seed=seed,
        quantiles=tuple(quantiles),
        budget=dict(budget or {}),
        origin=None if inputs is None else inputs.origin,
        targets=() if inputs is None else inputs.targets,
        steps_ahead=() if inputs is None else inputs.steps_ahead,
        tz=tz if inputs is None else inputs.tz,
        folds=folds,
        artifact_id=None if ref.artifact is None else ref.artifact.artifact_id,
    )


def _confirm_ended(ctx: WorkerContext, lease: Lease) -> bool | None:
    """Whether the job ended, read on a fresh connection; ``None`` if the DB is unreachable."""
    try:
        with contextlib.closing(ctx.connect()) as conn:
            row = conn.execute(
                "SELECT state FROM core.jobs WHERE id = %s", (lease.job.id,)
            ).fetchone()
    except (psycopg.Error, OSError):
        return None
    if row is None:
        return None
    return str(row[0]) in ENDED_STATES


def _record(conn: psycopg.Connection[Any], lease: Lease, runs: AttemptRuns) -> None:
    QueueClient(conn).record_manifest(lease, {"executor": runs.block()}, strict=True)


def _handle_entry(handle: RunHandle, adopted_from: int | None = None) -> dict[str, Any]:
    data = handle.to_json()
    return {
        "kind": data["kind"],
        "role": data["role"],
        "ref": data["ref"],
        "run_dir": data["run_dir"],
        "launch_id": data["launch_id"],
        "image": data["image"],
        "started_at": data["started_at"],
        "adopted_from": adopted_from,
    }


@dataclass(frozen=True)
class PreviousAttempt:
    """An earlier attempt of the job, as its run row recorded it.

    Attributes:
        attempt: The attempt number.
        outcome: How it ended (``preempted`` for a release), ``None`` while unfinished.
        as_of: The knowledge time the attempt was claimed with.
        block: Its ``manifest.executor`` block, if it recorded one.
    """

    attempt: int
    outcome: str | None
    as_of: datetime
    block: Mapping[str, Any] | None


def _previous_blocks(conn: psycopg.Connection[Any], lease: Lease) -> list[PreviousAttempt]:
    """The job's earlier attempts, newest first."""
    rows = conn.execute(
        "SELECT attempt, outcome, as_of, manifest -> 'executor' FROM core.runs"
        " WHERE job_id = %s AND attempt < %s ORDER BY attempt DESC",
        (lease.job.id, lease.attempt),
    ).fetchall()
    return [PreviousAttempt(int(a), o, as_of, block) for a, o, as_of, block in rows]


def inputs_as_of(ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease) -> datetime:
    """The knowledge time a train or backtest builds its inputs at, pinned across preemptions.

    A claim stamps the attempt with ``now``, so after a detach the new attempt's inputs would
    differ from the running container's and it could never be adopted. If the previous attempt
    was preempted and recorded an executor block, its ``inputs_as_of`` (else its own ``as_of``)
    is used again, which chains across any number of preemptions. After a failure or lease loss
    the inputs are fresh. The value is recorded in the attempt's executor block. With an
    executor that keeps no files nothing is recorded and ``lease.as_of`` stands.
    """
    if not ctx.executor.file_based:
        return lease.as_of
    pinned = lease.as_of
    for earlier in _previous_blocks(conn, lease):  # newest first
        if earlier.outcome != "preempted":
            break  # a failure or a lost lease: the inputs are fresh
        if earlier.block is not None:  # preempted before it recorded anything: look further back
            recorded = earlier.block.get("inputs_as_of")
            pinned = datetime.fromisoformat(recorded) if recorded else earlier.as_of
            break
    attempt = _attempt_runs(lease)
    attempt.inputs_as_of = format_ts(pinned)
    # Recorded at once, so a stop before the first run still leaves the pin for the next attempt.
    _record(conn, lease, attempt)
    return pinned


def _plugins_of(ref: ModelRef) -> Mapping[str, type[Forecaster]] | None:
    return None if ref.cls is None else {ref.plugin: ref.cls}


def _run_in_memory(
    ctx: WorkerContext,
    lease: Lease,
    keeper: LeaseKeeper,
    ref: ModelRef,
    request: RunRequest,
    workspace: Workspace,
) -> RunOutcome:
    """Run in this process: no files, no run manifest entry, nothing to wait for."""
    fingerprint = _fingerprint(request, "", None, DEFAULT_PROFILE)
    key = compute_run_key(lease.job.id, request.role, fingerprint)
    request = replace(request, run_key=key)
    prepared = PreparedRun(
        request=request,
        launch_id=new_launch_id(),
        run_dir=ctx.runs_root / key,
        job_id=str(lease.job.id),
        queue=lease.job.queue,
        workspace=replace(workspace, request=request),
        check=keeper.check,
        plugins=_plugins_of(ref),
    )
    executor = ctx.executor if not ctx.executor.file_based else InProcessExecutor()
    handle = executor.start(prepared)
    try:
        return executor.result(handle)
    finally:
        executor.cleanup(handle)


@dataclass(frozen=True)
class _Launched:
    """A finished run: its outcome and every handle whose files and record are still held."""

    outcome: RunOutcome
    handles: tuple[RunHandle, ...]
    run_dir: Path


def _entry_handle(
    executor: Executor, key: str, entry: Mapping[str, Any], queue: str
) -> RunHandle | None:
    """The handle a block entry describes, or ``None`` if another executor made it."""
    if entry.get("kind") != executor.kind:
        return None
    try:
        return executor.attach({**entry, "run_key": key, "queue": queue})
    except InvalidRunHandle as exc:  # the manifest names something the platform never made
        log.warning("ignoring run %r of an earlier attempt: %s", key[:40], exc)
        return None


def _kill_quietly(executor: Executor, handle: RunHandle) -> None:
    try:
        executor.kill(handle, "superseded by a new attempt")
        executor.cleanup(handle)
    except ExecutorError as exc:  # the new launch goes on: the sweeper catches what is left
        log.warning("could not stop earlier run %s: %s", handle.run_key, exc)


def _superseded_keys(runs: Mapping[str, Any], key: str, role: Role) -> list[str]:
    """Keys of an attempt's runs of ``role`` that a run of ``key`` replaces.

    One job can run several keys of one role in a row: an incremental fit that fails and the
    full fit it falls back to. Retrying the first must not kill the later one, which the retry may
    still reach. So when ``key`` is one of the attempt's runs, only the ones started before it are
    superseded (the order is by ``started_at``, since JSON objects keep no order). When it is not
    (the inputs changed), every run of the role is.
    """
    same = sorted(
        (k for k, entry in runs.items() if entry.get("role") == role),
        key=lambda k: str(runs[k].get("started_at", "")),
    )
    if key not in same:
        return same
    return same[: same.index(key)]


def _remove_run_dir(handle: RunHandle, runs_root: Path) -> None:
    """Delete the run directory a handle names, only if it is a run directory under the root."""
    run = Path(handle.run_dir)
    if (
        run.name != handle.run_key
        or run.is_symlink()
        or not run.resolve().is_relative_to(runs_root.resolve())
    ):
        log.warning("not removing %s: it is not a run directory under %s", run, runs_root)
        return
    shutil.rmtree(run, ignore_errors=True)


def _takeover(
    executor: Executor,
    previous: Sequence[PreviousAttempt],
    key: str,
    role: Role,
    queue: str,
    runs_root: Path,
) -> None:
    """Kill and clean up earlier runs of the same role that this run replaces."""
    for attempt in previous:
        runs = (attempt.block or {}).get("runs", {})
        for other in _superseded_keys(runs, key, role):
            handle = _entry_handle(executor, other, runs[other], queue)
            if handle is not None:
                _kill_quietly(executor, handle)
                _remove_run_dir(handle, runs_root)


@dataclass(frozen=True)
class _Adopted:
    handle: RunHandle
    from_attempt: int
    outcome: RunOutcome | None  # already read when the run had ended


def _try_adopt(
    executor: Executor, previous: Sequence[PreviousAttempt], key: str, queue: str
) -> _Adopted | None:
    """The newest earlier run of ``key`` that is still running or ended with an ok result.

    Anything else (an error result, an out-of-memory kill, a timeout, a vanished run) is not
    adopted: the caller starts a new launch and reuses the finished folds.
    """
    for attempt in previous:
        entry = (attempt.block or {}).get("runs", {}).get(key)
        if entry is None:
            continue
        handle = _entry_handle(executor, key, entry, queue)
        if handle is None:
            continue
        status = executor.status(handle)
        if status.state == "running":
            return _Adopted(handle, attempt.attempt, None)
        if status.state == "exited":
            try:
                outcome = executor.result(handle)
            except RunFailed:
                continue  # an error result: try again with the folds that finished
            return _Adopted(handle, attempt.attempt, outcome)
    return None


def _reusable(previous: Sequence[PreviousAttempt], key: str, run_dir: Path) -> tuple[str, ...]:
    """``launches/<id>/out/folds`` of earlier launches of ``key`` that still hold fold files."""
    found: list[str] = []
    for attempt in previous:
        entry = (attempt.block or {}).get("runs", {}).get(key)
        if entry is None:
            continue
        if not _LAUNCH_ID.fullmatch(str(entry.get("launch_id"))):
            log.warning("ignoring a malformed launch id in the manifest of run %r", key[:40])
            continue
        relative = f"launches/{entry['launch_id']}/out/folds"
        if (run_dir / relative).is_dir() and relative not in found:
            found.append(relative)
    return tuple(found)


def _track(ctx: WorkerContext, handle: RunHandle) -> None:
    if ctx.drain is not None:
        ctx.drain.run_started(handle)


def _run_files(
    ctx: WorkerContext,
    conn: psycopg.Connection[Any],
    lease: Lease,
    keeper: LeaseKeeper,
    ref: ModelRef,
    request: RunRequest,
    *,
    history: pa.Table,
    future: pa.Table | None = None,
    static: pa.Table | None = None,
) -> _Launched:
    """Run through the run-directory contract: stage, adopt or start, record, wait, read."""
    executor = ctx.executor
    profile = ref.profile
    if ref.image is not None:
        executor.check_image(ref.image)
    root = runs_root_for(executor, ctx.runs_root, ref.image)  # per image on ECS
    staged = stage_inputs(
        root, history=history, future=future, static=static, artifact=ref.artifact
    )
    key = compute_run_key(
        lease.job.id, request.role, _fingerprint(request, staged.fingerprint, ref.image, profile)
    )
    try:
        # Only a container that outlives its worker can be adopted: a child process cannot.
        previous = _previous_blocks(conn, lease) if is_detachable(executor.kind) else []
        queue = lease.job.queue
        _takeover(executor, previous, key, request.role, queue, root)
        adopted = _try_adopt(executor, previous, key, queue)
        run_dir = run_dir_for(root, key)
        reuse = () if adopted else _reusable(previous, key, run_dir)
        request = replace(request, run_key=key, wall_seconds=profile.wall_seconds, reuse=reuse)
        launch_id = new_launch_id()
        if adopted is None:
            run_dir = materialize(staged, root, request, launch_id)
        else:
            shutil.rmtree(staged.root, ignore_errors=True)  # the earlier run's inputs stand
    except BaseException:
        shutil.rmtree(staged.root, ignore_errors=True)
        raise
    superseded = _superseded(executor, previous, key, queue, adopted)
    handle: RunHandle | None = None
    ended: list[bool | None] = []  # what ``confirm_ended`` last saw, if the lease was lost

    def confirm() -> bool | None:
        ended.append(_confirm_ended(ctx, lease))
        return ended[-1]

    try:
        if adopted is not None:
            handle = adopted.handle
            log.info("adopting run %s of attempt %s", key, adopted.from_attempt)
        else:
            if is_detachable(executor.kind):
                # Written before the start: a start that times out may still have made the
                # container, and the next attempt then finds it by its labels and adopts it.
                provisional = RunHandle(
                    executor.kind, request.role, key, launch_id, "", str(run_dir),
                    None if ref.image is None else str(ref.image), datetime.now(UTC), queue,
                )  # fmt: skip
                _record_run(conn, lease, request, ref, provisional, None)
            handle = executor.start(
                PreparedRun(
                    request=request,
                    launch_id=launch_id,
                    run_dir=run_dir,
                    image=ref.image,
                    profile=profile,
                    job_id=str(lease.job.id),
                    queue=lease.job.queue,
                )
            )
        _track(ctx, handle)
        _record_run(
            conn, lease, request, ref, handle, None if adopted is None else adopted.from_attempt
        )
        wait_for(
            executor,
            handle,
            check=keeper.check,
            detaching=ctx.detaching,
            confirm_ended=confirm,
            wall_seconds=profile.wall_seconds,
        )
        outcome = adopted.outcome if adopted is not None else None
        return _Launched(outcome or executor.result(handle), (handle, *superseded), run_dir)
    except Detached:
        raise  # the run is left alone on purpose
    except LeaseLost:
        # Only a run of an ended job is ours to remove. Otherwise another attempt may have
        # adopted it, and its files must stay (the sweeper removes strays).
        if ended and ended[-1] is True:
            _release(executor, [h for h in (handle, *superseded) if h is not None], run_dir)
        raise
    except ExecutorUnavailable:
        # Transient (the launcher restarting, a timeout): the container may be healthy and
        # still running, so it and its files stay. The job is deferred, and the next attempt
        # adopts the run (or starts it again when it is gone).
        raise
    except BaseException:
        _release(executor, [h for h in (handle, *superseded) if h is not None], run_dir)
        raise
    finally:
        if ctx.drain is not None:
            ctx.drain.run_finished()


def _superseded(
    executor: Executor,
    previous: Sequence[PreviousAttempt],
    key: str,
    queue: str,
    adopted: _Adopted | None,
) -> list[RunHandle]:
    """Earlier launches of ``key`` that were not adopted: their containers go with this run."""
    if adopted is not None:
        return []
    found: list[RunHandle] = []
    for attempt in previous:
        entry = (attempt.block or {}).get("runs", {}).get(key)
        handle = None if entry is None else _entry_handle(executor, key, entry, queue)
        if handle is not None:
            found.append(handle)
    return found


def _record_run(
    conn: psycopg.Connection[Any],
    lease: Lease,
    request: RunRequest,
    ref: ModelRef,
    handle: RunHandle,
    adopted_from: int | None,
) -> None:
    attempt = _attempt_runs(lease)
    if request.role in FIT_ROLES:
        attempt.fit_image = None if ref.image is None else str(ref.image)
    attempt.runs[request.run_key] = _handle_entry(handle, adopted_from)
    _record(conn, lease, attempt)


def _release(executor: Executor, handles: Sequence[RunHandle], run_dir: Path) -> None:
    """Remove a run's containers and launch directories, and its inputs."""
    for handle in handles:
        try:
            executor.cleanup(handle)
        except ExecutorError as exc:  # keep going: the sweeper removes what is left
            log.warning("could not remove run %s: %s", handle.run_key, exc)
    shutil.rmtree(run_dir, ignore_errors=True)


def _runs_here(ctx: WorkerContext, ref: ModelRef) -> bool:
    """Whether a run happens in the worker's own process although its executor is file-based.

    A container backend runs model images only; a model without one (a plugin the platform image
    has, on a non-isolated profile) keeps running in the worker, as the deployment guide says.
    """
    return ref.image is None and ctx.executor.kind in CONTAINER_BACKENDS


def _execute(
    ctx: WorkerContext,
    conn: psycopg.Connection[Any],
    lease: Lease,
    keeper: LeaseKeeper,
    ref: ModelRef,
    request: RunRequest,
    workspace: Workspace,
    *,
    keep_files: bool = False,
) -> tuple[RunOutcome, Callable[[], None]]:
    """Run ``request`` on the worker's executor; the callable releases the run's files."""
    if ref.image is not None and not ctx.executor.file_based:
        ctx.executor.check_image(ref.image)  # an in-process executor refuses, it never ignores
    if not ctx.executor.file_based or _runs_here(ctx, ref):
        return _run_in_memory(ctx, lease, keeper, ref, request, workspace), _nothing
    if request.op in ("predict", "fit_incremental") and ref.artifact is None:
        raise ValueError(f"{request.op} on a file-based executor needs the version's artifact")
    launched = _run_files(
        ctx,
        conn,
        lease,
        keeper,
        ref,
        request,
        history=workspace.history,
        future=workspace.future,
        static=workspace.static,
    )

    def discard() -> None:
        _release(ctx.executor, launched.handles, launched.run_dir)

    if not keep_files:
        discard()
        return launched.outcome, _nothing
    return launched.outcome, discard


def _fit_dir(ctx: WorkerContext, lease: Lease) -> Path:
    return ctx.workdir / str(lease.job.id) / str(lease.attempt)


def _fit_result(outcome: RunOutcome, ref: ModelRef, discard: Callable[[], None]) -> FitResult:
    assert outcome.artifact_dir is not None and outcome.artifact is not None
    return FitResult(
        outcome.artifact_dir,
        outcome.artifact,
        outcome.requirements,
        ref.image,
        discard,
        outcome.python,
    )


def fit(
    ctx: WorkerContext,
    conn: psycopg.Connection[Any],
    lease: Lease,
    keeper: LeaseKeeper,
    ref: ModelRef,
    inputs: ForecastInputs,
    *,
    seed: int | None,
    role: Role = "train",
) -> FitResult:
    """Fit ``ref`` on ``inputs`` and save the artifact.

    Raises:
        RunFailed: If a file-based run failed or its output is invalid.
        Exception: With the in-process executor, whatever the plugin raised.
    """
    request = _request(ref, "fit", role, seed=seed, inputs=inputs)
    workspace = Workspace(
        request, inputs.history, inputs.future, inputs.static, out_dir=_fit_dir(ctx, lease)
    )
    outcome, discard = _execute(ctx, conn, lease, keeper, ref, request, workspace, keep_files=True)
    return _fit_result(outcome, ref, discard)


def fit_incremental(
    ctx: WorkerContext,
    conn: psycopg.Connection[Any],
    lease: Lease,
    keeper: LeaseKeeper,
    parent: ModelRef,
    inputs: ForecastInputs,
    *,
    seed: int | None,
    budget: Mapping[str, float],
) -> FitResult:
    """Continue ``parent`` on ``inputs`` (a history the caller already cut) and save the result."""
    request = _request(parent, "fit_incremental", "train", seed=seed, budget=budget, inputs=inputs)
    workspace = Workspace(
        request,
        inputs.history,
        inputs.future,
        inputs.static,
        artifact=parent.artifact,
        loaded=parent.loaded,
        out_dir=_fit_dir(ctx, lease),
    )
    outcome, discard = _execute(
        ctx, conn, lease, keeper, parent, request, workspace, keep_files=True
    )
    return _fit_result(outcome, parent, discard)


def predict(
    ctx: WorkerContext,
    conn: psycopg.Connection[Any],
    lease: Lease,
    keeper: LeaseKeeper,
    ref: ModelRef,
    inputs: ForecastInputs,
    *,
    quantiles: Sequence[float],
) -> ForecastOutput:
    """Forecast ``inputs`` with the model ``ref`` names."""
    request = _request(ref, "predict", "predict", seed=None, quantiles=quantiles, inputs=inputs)
    workspace = Workspace(
        request,
        inputs.history,
        inputs.future,
        inputs.static,
        artifact=ref.artifact,
        loaded=ref.loaded,
    )
    outcome, _ = _execute(ctx, conn, lease, keeper, ref, request, workspace)
    assert outcome.forecast is not None
    return outcome.forecast


def folds(
    ctx: WorkerContext,
    conn: psycopg.Connection[Any],
    lease: Lease,
    keeper: LeaseKeeper,
    ref: ModelRef,
    history: pa.Table,
    folds: Sequence[Fold],
    *,
    seed: int | None,
    quantiles: Sequence[float],
    role: Role,
    tz: str = "UTC",
) -> list[pa.Table]:
    """Fit and forecast every fold; one forecast table per fold, in order.

    The full ``history`` is written once; each fold sees ``history_start <= ds <= origin``.
    """
    request = _request(
        ref, "folds", role, seed=seed, quantiles=quantiles, tz=tz, folds=tuple(folds)
    )
    outcome, _ = _execute(ctx, conn, lease, keeper, ref, request, Workspace(request, history))
    return [outcome.folds[key] for key in outcome.fold_order]


def version_ref(
    ctx: WorkerContext,
    name: str,
    version: int,
    *,
    plugin: str,
    plugin_version: str,
    params: Mapping[str, Any],
    loaded: Forecaster | None = None,
    cls: type[Forecaster] | None = None,
) -> ModelRef:
    """A reference to a registered version; its artifact files are fetched only when the
    executor reads files."""
    artifact = ctx.registry.fetch_artifact(name, version) if ctx.executor.file_based else None
    return ModelRef(plugin, plugin_version, params, artifact=artifact, loaded=loaded, cls=cls)


def profile_of(ctx: WorkerContext, spec: ForecastSpec) -> ResourceProfile:
    """The resource profile of the spec's ``model.compute``.

    Only a file-based executor applies limits, so with the in-process executor the default
    profile stands and the name is not looked up.

    Raises:
        LookupError: If this deployment defines no profile of that name.
    """
    if not ctx.executor.file_based:
        return DEFAULT_PROFILE
    return profile_for(spec, ctx.profiles)


def placed_ref(
    ctx: WorkerContext,
    name: str,
    version: int,
    placement: Placement,
    *,
    profile: ResourceProfile = DEFAULT_PROFILE,
    loaded: Forecaster | None = None,
    cls: type[Forecaster] | None = None,
    with_artifact: bool = True,
) -> ModelRef:
    """A reference to a registered version at the place it runs (``resolve_version``).

    The params come from the version's artifact manifest, which is fetched without loading its
    plugin, so a version trained in a model image needs no plugin installed here. The artifact
    files travel with the reference only when the executor reads files and the run uses them
    (``with_artifact``: a predict or an incremental fit does, a refit of its params does not).
    """
    fetched = ctx.registry.fetch_artifact(name, version)
    plugin, plugin_version = placement.plugin, placement.plugin_version
    if placement.image is None:
        # Here the artifact is the truth about what must be installed, as when loading it.
        plugin, plugin_version = fetched.manifest.plugin, fetched.manifest.plugin_version
        installed = ctx.plugins.classes().get(plugin)
        if installed is None or installed.version != plugin_version:
            image_tag = ctx.registry.get_version(name, version).tags.get("image_tag")
            raise PluginNotInstalled(plugin, plugin_version, image_tag)
    return ModelRef(
        plugin,
        plugin_version,
        fetched.manifest.params,
        image=placement.image,
        artifact=fetched if with_artifact and ctx.executor.file_based else None,
        loaded=loaded,
        cls=cls,
        profile=profile,
    )
