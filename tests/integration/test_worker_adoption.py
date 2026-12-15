"""A detached model run is adopted by the next attempt, and only runs of ended jobs are killed.

Postgres plus a detachable ``SubprocessExecutor``. The child runs the real runner with the
AR fit made slow and counting how often it fits through a file.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import psycopg
import pytest

from peyto.executor.port import Detached, ImageRef, RunHandle
from peyto.executor.subprocess import SubprocessExecutor
from peyto.executor.sweep import sweep_once
from peyto.jobqueue import Lease, QueueClient
from peyto.jobqueue.client import LeaseLost
from peyto.jobqueue.lease import LeaseKeeper
from peyto.plugins.ar_recursive import ARRecursive
from peyto.testing import make_inputs
from peyto.worker import modelops
from peyto.worker.context import WorkerContext
from peyto.worker.modelops import ModelRef

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
FIT_SECONDS = 12
WAIT = 90.0
# An image-backed ref: only those go through the (container-kind) executor, which can be adopted.
IMAGE = ImageRef.parse(f"registry.example.com/peyto/models@sha256:{'a' * 64}")
REF = ModelRef("ar_recursive", ARRecursive.version, {}, image=IMAGE, cls=ARRecursive)


class SwitchKeeper:
    """A lease keeper stand-in: ``check`` raises ``LeaseLost`` once ``lose`` was called."""

    def __init__(self) -> None:
        self._lost = threading.Event()

    def lose(self) -> None:
        self._lost.set()

    def check(self) -> None:
        if self._lost.is_set():
            raise LeaseLost("lost")


def _keeper(keeper: SwitchKeeper) -> LeaseKeeper:
    return cast(LeaseKeeper, keeper)


class Outcome:
    """The result of a ``modelops.fit`` running in a thread."""

    def __init__(self) -> None:
        self.result: Any = None
        self.error: BaseException | None = None


@pytest.fixture
def fit_counter(tmp_path: Path) -> Path:
    return tmp_path / "fits.log"


@pytest.fixture
def command(tmp_path: Path, fit_counter: Path) -> list[str]:
    script = tmp_path / "slow_runner.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import sys, time
            from peyto.plugins import ar_recursive as sn
            from peyto.runner import main as runner

            real_fit = sn.ARRecursive.fit

            def slow_fit(self, inputs, *, seed=None):
                with open({str(fit_counter)!r}, "a") as handle:
                    handle.write("fit\\n")
                time.sleep({FIT_SECONDS})
                return real_fit(self, inputs, seed=seed)

            sn.ARRecursive.fit = slow_fit
            sys.exit(runner.main(sys.argv[1:]))
            """
        ),
        encoding="utf-8",
    )
    return [sys.executable, str(script)]


@pytest.fixture
def make_ctx(
    tmp_path: Path, connect_as: Callable[..., psycopg.Connection[Any]], command: list[str]
) -> Callable[..., WorkerContext]:
    def build(worker: str = "w1", executor: SubprocessExecutor | None = None) -> WorkerContext:
        return WorkerContext(
            connect=lambda: connect_as("exp_role"),
            features=None,  # type: ignore[arg-type]
            registry=None,  # type: ignore[arg-type]
            image_tag=None,
            workdir=tmp_path / worker,
            worker_id=worker,
            executor=executor or DetachableSubprocess(command, kill_grace_seconds=5.0),
            runs_dir=tmp_path / "runs",  # one runs volume for every worker
        )

    return build


class DetachableSubprocess(SubprocessExecutor):
    """A child process that stands in for a container backend (a real subprocess child cannot
    outlive its worker, so the worker never adopts one); the kind is the launcher's."""

    kind = "launcher"
    detachable = True

    def check_image(self, image: ImageRef) -> None:
        """Accepts every image, as a container backend with the image pulled would."""


def _claim(db: Db, worker: str) -> Lease:
    lease = QueueClient(db["exp"]).claim("experiment", worker)
    assert lease is not None
    return lease


def _fit_in_thread(
    ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease, keeper: Any, inputs: Any
) -> tuple[threading.Thread, Outcome]:
    outcome = Outcome()

    def work() -> None:
        try:
            outcome.result = modelops.fit(ctx, conn, lease, _keeper(keeper), REF, inputs, seed=1)
        except BaseException as exc:
            outcome.error = exc

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread, outcome


def _block(db: Db, job_id: UUID, attempt: int) -> dict[str, Any] | None:
    row = (
        db["super"]
        .execute(
            "SELECT manifest -> 'executor' FROM core.runs WHERE job_id = %s AND attempt = %s",
            (job_id, attempt),
        )
        .fetchone()
    )
    return None if row is None else row[0]


def _wait_for_block(db: Db, job_id: UUID, attempt: int) -> dict[str, Any]:
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        block = _block(db, job_id, attempt)
        if block and block.get("runs"):
            return block
        time.sleep(0.2)
    raise AssertionError("the run was never recorded")


def _process_state(pid: str) -> str:
    done = subprocess.run(["ps", "-o", "stat=", "-p", pid], capture_output=True, text=True)
    return done.stdout.strip()[:1]


def _fits(path: Path) -> int:
    return len(path.read_text().splitlines()) if path.exists() else 0


def _handle_of(block: dict[str, Any], queue: str = "experiment") -> RunHandle:
    (key, entry), *_ = block["runs"].items()
    return RunHandle.from_json({**entry, "run_key": key, "queue": queue})


def _start_job(db: Db, insert_job: Callable[..., UUID]) -> UUID:
    return insert_job(db["api"], kind="train", queue="experiment", spec_name="s")


def _detach(
    db: Db, ctx: WorkerContext, lease: Lease, keeper: SwitchKeeper, thread: threading.Thread
) -> None:
    """What a stopping worker does: set detaching, abandon the keeper, release the job."""
    ctx.detaching.set()
    keeper.lose()
    assert QueueClient(db["exp"]).release(lease, "worker stopping; run detached") == "released"
    thread.join(WAIT)


def test_release_then_reclaim_adopts_without_refit(
    db: Db,
    insert_job: Callable[..., UUID],
    make_ctx: Callable[..., WorkerContext],
    fit_counter: Path,
) -> None:
    job_id = _start_job(db, insert_job)
    inputs = make_inputs(n_series=2, n_periods=40)
    first, first_keeper = _claim(db, "w1"), SwitchKeeper()
    ctx1 = make_ctx("w1")
    thread, outcome = _fit_in_thread(ctx1, db["exp"], first, first_keeper, inputs)
    _wait_for_block(db, job_id, 1)
    _detach(db, ctx1, first, first_keeper, thread)
    assert isinstance(outcome.error, Detached)

    second = _claim(db, "w2")  # a restarted worker: a new process, a new executor
    assert second.attempt == 2
    result = modelops.fit(
        make_ctx("w2"), db["exp"], second, _keeper(SwitchKeeper()), REF, inputs, seed=1
    )
    assert result.artifact_dir.is_dir() and result.manifest.plugin == "ar_recursive"
    assert _fits(fit_counter) == 1  # adopted: the model was fitted once
    adopted = _block(db, job_id, 2)
    assert adopted is not None
    ((_, entry),) = adopted["runs"].items()
    assert entry["adopted_from"] == 1
    earlier = _block(db, job_id, 1)
    assert earlier is not None
    assert entry["launch_id"] == next(iter(earlier["runs"].values()))["launch_id"]
    result.discard()


def test_backtest_without_origin_adopts_after_preemption(
    db: Db,
    insert_job: Callable[..., UUID],
    make_ctx: Callable[..., WorkerContext],
    fit_counter: Path,
) -> None:
    """The inputs' knowledge time is pinned, so the second attempt builds the same inputs."""
    job_id = _start_job(db, insert_job)

    def inputs_at(as_of: datetime) -> Any:
        # Stands in for a feature read: what is known depends on the knowledge time.
        return make_inputs(n_series=2, n_periods=20 + as_of.microsecond % 20)

    first, first_keeper = _claim(db, "w1"), SwitchKeeper()
    ctx1 = make_ctx("w1")
    pinned = modelops.inputs_as_of(ctx1, db["exp"], first)
    thread, _ = _fit_in_thread(ctx1, db["exp"], first, first_keeper, inputs_at(pinned))
    _wait_for_block(db, job_id, 1)
    _detach(db, ctx1, first, first_keeper, thread)

    second = _claim(db, "w2")
    assert second.as_of > first.as_of  # a claim stamps a fresh time ...
    ctx2 = make_ctx("w2")
    again = modelops.inputs_as_of(ctx2, db["exp"], second)
    assert again == pinned  # ... which the pin overrides
    result = modelops.fit(
        ctx2, db["exp"], second, _keeper(SwitchKeeper()), REF, inputs_at(again), seed=1
    )
    assert _fits(fit_counter) == 1
    result.discard()


def test_old_worker_lease_lost_after_reap_does_not_kill_adopted_run(
    db: Db,
    insert_job: Callable[..., UUID],
    make_ctx: Callable[..., WorkerContext],
    fit_counter: Path,
) -> None:
    job_id = _start_job(db, insert_job)
    inputs = make_inputs(n_series=2, n_periods=40)
    first, old_keeper = _claim(db, "w1"), SwitchKeeper()
    ctx1 = make_ctx("w1")
    old_thread, old = _fit_in_thread(ctx1, db["exp"], first, old_keeper, inputs)
    _wait_for_block(db, job_id, 1)

    db["super"].execute(
        "UPDATE core.jobs SET heartbeat_at = now() - interval '1 hour' WHERE id = %s", (job_id,)
    )
    db["exp"].execute("SELECT * FROM core.reap_jobs(120, 3)").fetchall()
    second = _claim(db, "w2")
    new_thread, new = _fit_in_thread(make_ctx("w2"), db["exp"], second, SwitchKeeper(), inputs)
    _wait_for_block(db, job_id, 2)

    old_keeper.lose()  # the old worker learns it lost the lease
    old_thread.join(WAIT)
    assert isinstance(old.error, LeaseLost)  # it stops waiting ...
    new_thread.join(WAIT)
    assert new.error is None and new.result is not None  # ... and did not kill the adopted run
    assert _fits(fit_counter) == 1
    new.result.discard()


def test_cancel_kills_run(
    db: Db,
    insert_job: Callable[..., UUID],
    make_ctx: Callable[..., WorkerContext],
) -> None:
    job_id = _start_job(db, insert_job)
    inputs = make_inputs(n_series=2, n_periods=40)
    lease, keeper = _claim(db, "w1"), SwitchKeeper()
    ctx = make_ctx("w1")
    thread, outcome = _fit_in_thread(ctx, db["exp"], lease, keeper, inputs)
    block = _wait_for_block(db, job_id, 1)
    handle = _handle_of(block)
    db["super"].execute("UPDATE core.jobs SET state = 'CANCELLED' WHERE id = %s", (job_id,))
    keeper.lose()
    thread.join(WAIT)
    assert isinstance(outcome.error, LeaseLost)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and _process_state(handle.ref) not in ("", "Z"):
        time.sleep(0.2)
    # Gone, or a zombie nobody has waited for yet: either way it no longer runs.
    assert _process_state(handle.ref) in ("", "Z")


def test_old_worker_cannot_publish_after_adoption(
    db: Db,
    insert_job: Callable[..., UUID],
) -> None:
    job_id = _start_job(db, insert_job)
    client = QueueClient(db["exp"])
    first = _claim(db, "w1")
    assert client.release(first, "worker stopping; run detached") == "released"
    second = _claim(db, "w2")
    with pytest.raises(LeaseLost):
        client.finish(first, "SUCCEEDED", None, strict=True)
    with pytest.raises(LeaseLost):
        client.record_manifest(first, {"executor": {"runs": {}}}, strict=True)
    row = db["super"].execute("SELECT state, worker_id FROM core.jobs WHERE id = %s", (job_id,))
    assert row.fetchone() == ("RUNNING", second.worker_id)


def _sweep(db: Db, ctx: WorkerContext, tmp_path: Path) -> Any:
    return sweep_once(
        ctx.executor,
        db["exp"],
        datetime.now(UTC),
        timedelta(0),  # no grace: only the liveness rule decides
        timedelta(hours=24),
        runs_root=tmp_path / "runs",
        wall_seconds=21600,
    )


def test_sweeper_kills_run_of_cancelled_job(
    db: Db,
    insert_job: Callable[..., UUID],
    make_ctx: Callable[..., WorkerContext],
    tmp_path: Path,
) -> None:
    job_id = _start_job(db, insert_job)
    lease, keeper = _claim(db, "w1"), SwitchKeeper()
    ctx = make_ctx("w1")
    thread, _ = _fit_in_thread(ctx, db["exp"], lease, keeper, make_inputs(n_series=2, n_periods=40))
    handle = _handle_of(_wait_for_block(db, job_id, 1))
    assert _sweep(db, ctx, tmp_path).killed == []  # named by a RUNNING job
    db["super"].execute("UPDATE core.jobs SET state = 'CANCELLED' WHERE id = %s", (job_id,))
    assert _sweep(db, ctx, tmp_path).killed == [handle.run_key]
    thread.join(WAIT)


def test_sweeper_spares_run_named_by_pending_job_of_other_queue(
    db: Db,
    insert_job: Callable[..., UUID],
    make_ctx: Callable[..., WorkerContext],
    tmp_path: Path,
) -> None:
    job_id = _start_job(db, insert_job)
    lease, keeper = _claim(db, "w1"), SwitchKeeper()
    ctx = make_ctx("w1")
    thread, _ = _fit_in_thread(ctx, db["exp"], lease, keeper, make_inputs(n_series=2, n_periods=40))
    handle = _handle_of(_wait_for_block(db, job_id, 1))
    db["super"].execute("UPDATE core.jobs SET state = 'CANCELLED' WHERE id = %s", (job_id,))

    other = insert_job(db["api"], kind="predict", queue="inference")
    inference = QueueClient(db["inf"])
    claimed = inference.claim("inference", "w9")
    assert claimed is not None and claimed.job.id == other
    inference.record_manifest(
        claimed, {"executor": {"runs": {handle.run_key: {"role": "train"}}}}, strict=True
    )
    assert inference.release(claimed, "worker stopping; run detached") == "released"

    assert _sweep(db, ctx, tmp_path).killed == []  # a PENDING job of another queue names it
    db["super"].execute("UPDATE core.jobs SET state = 'CANCELLED' WHERE id = %s", (other,))
    assert _sweep(db, ctx, tmp_path).killed == [handle.run_key]
    thread.join(WAIT)
