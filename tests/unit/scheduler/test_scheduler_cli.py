"""peyto-scheduler: key handling, argument checks and the one-shot tick."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from peyto.scheduler import cli
from peyto.scheduler.client import ApiClient


def test_key_from_the_environment_wins_over_the_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    key_file = tmp_path / "key"
    key_file.write_text("pk_file\n")
    monkeypatch.setenv("K", "pk_env")
    assert cli.read_key("K", str(key_file)) == "pk_env"
    monkeypatch.delenv("K")
    assert cli.read_key("K", str(key_file)) == "pk_file"


def test_key_file_is_read_on_every_call_and_may_be_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("K", raising=False)
    key_file = tmp_path / "key"
    assert cli.read_key("K", str(key_file)) is None
    key_file.write_text("pk_late\n")
    assert cli.read_key("K", str(key_file)) == "pk_late"
    key_file.write_text("")
    assert cli.read_key("K", str(key_file)) is None
    assert cli.read_key("K", None) is None


def test_once_without_a_key_exits_with_usage_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PEYTO_SCHEDULER_KEY", raising=False)
    assert cli.main(["--once", "--key-file", "/nonexistent/key"]) == cli.EXIT_USAGE


@pytest.mark.parametrize(
    "argv",
    [
        ["--backfill", "s"],
        ["--backfill", "s", "--start", "2026-12-07T00:00:00"],
        ["--tick", "soon"],
        ["--catch-up", "0s"],
        ["--tick", "5m", "--catch-up", "1m"],  # fires between two ticks would be lost
    ],
)
def test_bad_arguments_are_a_usage_error(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == cli.EXIT_USAGE


def test_once_runs_one_tick_against_the_api(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.method} {request.url.path} {request.headers['X-API-Key']}")
        return httpx.Response(200, json={"calendars": {}, "schedules": []})

    def build(base_url: str, key: str) -> ApiClient:
        http = httpx.Client(base_url=base_url, transport=httpx.MockTransport(handler))
        return ApiClient(base_url, key, http=http)

    monkeypatch.setenv("PEYTO_SCHEDULER_KEY", "pk_test")
    monkeypatch.setattr(cli, "ApiClient", build)
    assert cli.main(["--once", "--api", "http://api"]) == 0
    assert seen == ["GET /v1/schedules pk_test"]


def test_the_builtin_scheduler_refuses_to_run_next_to_prefect(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PEYTO_SCHEDULER_MODE", "prefect")
    monkeypatch.setenv("PEYTO_SCHEDULER_KEY", "pk_test")
    assert cli.main(["--once", "--api", "http://nowhere.invalid"]) == 0
    assert "Prefect scheduler owns the timing" in capsys.readouterr().err


def test_a_crashing_tick_is_logged_and_the_next_tick_still_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def crash(*_: object) -> None:
        calls.append(1)
        raise RuntimeError("boom")

    monkeypatch.setenv("PEYTO_SCHEDULER_KEY", "pk_test")
    monkeypatch.setattr(cli, "run_tick", crash)
    args = cli._parser().parse_args(["--api", "http://api"])
    connection = cli._Connection(args)
    state = cli.FireState()
    grids = cli.GridCache()
    for _ in range(2):  # the loop body: no exception escapes, so the loop goes on
        assert cli._one_tick(args, connection, state, grids, cli.timedelta(hours=1)) == 1
    assert len(calls) == 2
    connection.close()
