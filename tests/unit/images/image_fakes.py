"""Fakes for the image build: a docker that runs the real runner in-process, and the catalog API."""

from __future__ import annotations

import io
import json
from collections.abc import Mapping, Sequence
from contextlib import redirect_stdout
from pathlib import Path

import httpx

from peyto.contracts import Forecaster
from peyto.images.process import CommandResult
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.runner import ops
from peyto.runner.main import run_dir

__all__ = ["PLUGINS", "FakeCatalog", "FakeDocker"]

PLUGINS: Mapping[str, type[Forecaster]] = {"seasonal_naive": SeasonalNaive}
BUILT_DIGEST = "sha256:" + "c" * 64
ANY_EXIT = 5


class FakeDocker:
    """Answers ``docker`` and ``uv`` command lines; ``calls`` lists what was asked, in order.

    ``describe``, ``conformance`` and ``run`` execute the real runner code on the real run
    directory, so the smoke run is judged by the same validation as a worker's.
    """

    def __init__(
        self,
        *,
        conformance_ok: bool = True,
        fail_op: str | None = None,
        build_ok: bool = True,
    ) -> None:
        self.conformance_ok = conformance_ok
        self.fail_op = fail_op
        self.build_ok = build_ok
        self.calls: list[str] = []
        self.argvs: list[list[str]] = []
        self.dockerfiles: list[str] = []

    def __call__(
        self, argv: Sequence[str], *, cwd: Path | None = None, env: Mapping[str, str] | None = None
    ) -> CommandResult:
        self.argvs.append(list(argv))
        if argv[:3] == ["docker", "buildx", "build"]:
            return self._buildx(list(argv))
        if argv[:2] == ["docker", "run"]:
            return self._run(list(argv))
        raise AssertionError(f"unexpected command {list(argv)}")

    def _buildx(self, argv: list[str]) -> CommandResult:
        self.calls.append("buildx")
        context = Path(argv[-1])
        dockerfile = context / "Dockerfile"
        if dockerfile.is_file():
            self.dockerfiles.append(dockerfile.read_text("utf-8"))
        if not self.build_ok:
            return CommandResult(1, stderr="pip check failed: numpy 1.0 is not supported")
        Path(argv[argv.index("--metadata-file") + 1]).write_text(
            json.dumps({"containerimage.digest": BUILT_DIGEST}), encoding="utf-8"
        )
        return CommandResult(0)

    def _run(self, argv: list[str]) -> CommandResult:
        at = next(i for i, a in enumerate(argv) if "@sha256:" in a)
        command = argv[at + 1 :]
        if command[0] in ("describe", "conformance"):
            return self._inspect(command)
        return self._launch(argv, command)

    def _inspect(self, command: list[str]) -> CommandResult:
        name = command[command.index("--plugin") + 1]
        self.calls.append(f"{command[0]}:{name}")
        if command[0] == "describe":
            return CommandResult(0, json.dumps(ops.describe(name, PLUGINS)))
        report = ops.conformance(PLUGINS[name])
        report["ok"] = report["ok"] and self.conformance_ok
        if not self.conformance_ok:
            report["failed"] = {"some_check": "boom"}
        return CommandResult(0 if report["ok"] else ANY_EXIT, json.dumps(report))

    def _launch(self, argv: list[str], command: list[str]) -> CommandResult:
        launch = command[command.index("--launch") + 1]
        mounts = [argv[i + 1] for i, a in enumerate(argv) if a == "-v"]
        source = Path(mounts[0].split(":")[0])  # <run dir>/in, read-only
        directory = source.parent
        request = json.loads((source / "request.json").read_text("utf-8"))
        self.calls.append(f"run:{request['op']}")
        if request["op"] == self.fail_op:
            return CommandResult(ANY_EXIT, stderr="the model crashed")
        with redirect_stdout(io.StringIO()):
            code = run_dir(directory, launch, plugins=PLUGINS, exit_fn=lambda _: None)
        return CommandResult(int(code))


class FakeCatalog:
    """An in-memory ``/v1/model-images``; ``requests`` lists ``METHOD path`` in order."""

    def __init__(self, rows: list[dict[str, object]] | None = None) -> None:
        self.rows: list[dict[str, object]] = rows or []
        self.requests: list[str] = []
        self.page_size = 2
        self.legacy_list = False  # answer with a bare list, as an API from before paging did
        self.posted: list[dict[str, object]] = []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(f"{request.method} {request.url.path}")
        assert request.headers["X-API-Key"] == "k"
        if request.method == "GET":
            plugin = request.url.params.get("plugin")
            everything = request.url.params.get("include_retired") == "true"
            rows = [
                r
                for r in self.rows
                if (plugin is None or r["plugin"] == plugin)
                and (everything or not r.get("retired_at"))
            ]
            if self.legacy_list:
                return httpx.Response(200, json=rows)
            start = int(request.url.params.get("cursor", "0"))
            end = start + self.page_size
            return httpx.Response(
                200,
                json={
                    "items": rows[start:end],
                    "next_cursor": str(end) if end < len(rows) else None,
                },
            )
        body = json.loads(request.content)
        self.posted.append(body)
        row = {**body, "created_at": "2026-12-12T00:00:00Z", "created_by": "ci"}
        self.rows.append(row)
        return httpx.Response(201, json=row)
