"""``peyto-load``: file validation, knowledge-time grouping and the command's exit codes."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from peyto.features.load import ObservationFileError, load_file, main, read_observation_file

T0 = datetime(2026, 1, 1, tzinfo=UTC)
LOADED = datetime(2026, 2, 1, tzinfo=UTC)


class FakeCursor:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def executemany(self, sql: str, rows: list[tuple[Any, ...]]) -> None:
        self._rows.extend((sql.split("INTO")[1].split("(")[0].strip(), *r) for r in rows)


class FakeConn:
    """Records inserted rows as (table, *values)."""

    def __init__(self) -> None:
        self.rows: list[tuple[Any, ...]] = []

    def cursor(self) -> FakeCursor:
        return FakeCursor(self.rows)

    def __enter__(self) -> FakeConn:
        return self

    def __exit__(self, *_: object) -> None:
        return None


def _write_parquet(path: Path, **columns: list[Any]) -> Path:
    pq.write_table(pa.table(columns), path)
    return path


def _basic(path: Path) -> Path:
    return _write_parquet(
        path,
        series_id=["a", "a", "b"],
        ds=[T0, T0 + timedelta(days=1), T0],
        y=[1.0, 2.0, 3.5],
    )


def test_a_parquet_file_loads_into_the_dataset_with_the_loaded_at_time(tmp_path: Path) -> None:
    conn = FakeConn()
    n = load_file(conn, _basic(tmp_path / "o.parquet"), "d1", LOADED)  # type: ignore[arg-type]
    assert n == 3
    assert {r[0] for r in conn.rows} == {"features.observations"}
    assert sorted((r[1], r[2], r[3], r[4], r[5]) for r in conn.rows) == [
        ("d1", "a", T0, 1.0, LOADED),
        ("d1", "a", T0 + timedelta(days=1), 2.0, LOADED),
        ("d1", "b", T0, 3.5, LOADED),
    ]


def test_a_csv_file_with_naive_timestamps_is_read_as_utc(tmp_path: Path) -> None:
    path = tmp_path / "o.csv"
    path.write_text("series_id,ds,y\na,2026-01-01 00:00:00,1.5\na,2026-01-02 00:00:00,2\n")
    ((stamp, table),) = read_observation_file(path, LOADED)
    assert stamp == LOADED
    assert table.schema.field("ds").type == pa.timestamp("us", tz="UTC")
    assert table.column("ds").to_pylist() == [T0, T0 + timedelta(days=1)]
    assert table.column("y").to_pylist() == [1.5, 2.0]


def test_event_timestamp_is_the_knowledge_time_and_gaps_fall_back_to_loaded_at(
    tmp_path: Path,
) -> None:
    known = datetime(2026, 1, 5, tzinfo=UTC)
    path = _write_parquet(
        tmp_path / "o.parquet",
        series_id=["a", "a", "a"],
        ds=[T0, T0 + timedelta(days=1), T0],
        y=[1.0, 2.0, 1.5],
        event_timestamp=[known, None, LOADED + timedelta(days=1)],
    )
    batches = read_observation_file(path, LOADED)
    assert [s for s, _ in batches] == [known, LOADED, LOADED + timedelta(days=1)]
    assert [t.num_rows for _, t in batches] == [1, 1, 1]


def test_the_feast_target_writes_target_values_with_the_knowledge_time(tmp_path: Path) -> None:
    conn = FakeConn()
    load_file(conn, _basic(tmp_path / "o.parquet"), "ignored", LOADED, target="feast")  # type: ignore[arg-type]
    assert {r[0] for r in conn.rows} == {"features.target_values"}
    assert {r[4] for r in conn.rows} == {LOADED}


@pytest.mark.parametrize(
    ("columns", "match"),
    [
        ({"series_id": ["a"], "ds": [T0]}, "missing column.*y"),
        ({"series_id": ["a"], "ds": [T0], "y": [None]}, "column y has empty"),
        ({"series_id": [None], "ds": [T0], "y": [1.0]}, "column series_id has empty"),
        ({"series_id": ["a"], "ds": ["soon"], "y": [1.0]}, "column ds is not a timestamp"),
        ({"series_id": ["a"], "ds": [T0], "y": ["x"]}, "column y is not numeric"),
        ({"series_id": ["a", "a"], "ds": [T0, T0], "y": [1.0, 2.0]}, "two values"),
    ],
)
def test_malformed_input_is_rejected_with_a_message(
    tmp_path: Path, columns: dict[str, list[Any]], match: str
) -> None:
    path = _write_parquet(tmp_path / "o.parquet", **columns)
    with pytest.raises(ObservationFileError, match=match):
        read_observation_file(path, LOADED)


def test_an_unknown_file_type_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "o.txt").write_text("x")
    with pytest.raises(ObservationFileError, match=r"\.parquet or \.csv"):
        read_observation_file(tmp_path / "o.txt", LOADED)


def test_main_loads_through_the_connect_hook_and_reports_the_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PEYTO_FEATURES_LOADER_DSN", "postgresql://feature_loader@h/db")
    monkeypatch.delenv("PEYTO_FEATURE_SOURCE", raising=False)
    seen: list[str] = []
    conn = FakeConn()

    def connect(dsn: str) -> FakeConn:
        seen.append(dsn)
        return conn

    path = _basic(tmp_path / "o.parquet")
    argv = ["--dataset", "d", "--file", str(path), "--loaded-at", "2026-02-01"]
    assert main(argv, connect=connect) == 0  # type: ignore[arg-type]
    assert seen == ["postgresql://feature_loader@h/db"]
    assert len(conn.rows) == 3
    assert "loaded 3 rows into postgres" in capsys.readouterr().out


def test_main_exits_2_without_a_dsn_and_for_a_bad_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_parquet(tmp_path / "o.parquet", series_id=["a"])
    argv = ["--dataset", "d", "--file", str(path), "--loaded-at", "2026-02-01T00:00:00Z"]
    monkeypatch.delenv("PEYTO_FEATURES_LOADER_DSN", raising=False)
    assert main(argv) == 2
    assert "PEYTO_FEATURES_LOADER_DSN" in capsys.readouterr().err
    monkeypatch.setenv("PEYTO_FEATURES_LOADER_DSN", "postgresql://x@h/db")
    assert main(argv, connect=lambda _: FakeConn()) == 2  # type: ignore[arg-type,return-value]
    assert "missing column" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (psycopg.OperationalError("connection to server at secret-host failed"), 2),
        (psycopg.errors.UndefinedTable("relation x does not exist"), 1),
    ],
)
def test_main_reports_database_errors_in_one_line_without_the_dsn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: psycopg.Error,
    code: int,
) -> None:
    dsn = "postgresql://loader:hunter2@secret-host/db"
    monkeypatch.setenv("PEYTO_FEATURES_LOADER_DSN", dsn)
    path = _basic(tmp_path / "o.parquet")

    def connect(_: str) -> FakeConn:
        raise error

    argv = ["--dataset", "d", "--file", str(path), "--loaded-at", "2026-02-01"]
    assert main(argv, connect=connect) == code  # type: ignore[arg-type]
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1 and err.startswith("peyto-load:")
    assert "hunter2" not in err and dsn not in err


def test_the_file_argument_keeps_a_uri_intact() -> None:
    from peyto.features.load import _parser

    args = _parser().parse_args(
        ["--dataset", "d", "--file", "s3://bucket/ingest/obs.parquet", "--loaded-at", "2026-12-10"]
    )
    assert str(args.file) == "s3://bucket/ingest/obs.parquet"


def test_a_uri_is_read_through_pyarrow_filesystems(tmp_path: Path) -> None:
    path = tmp_path / "obs.csv"
    path.write_text("series_id,ds,y\na,2026-01-01T00:00:00Z,1.0\n")
    batches = read_observation_file(path.as_uri(), LOADED)
    assert sum(table.num_rows for _, table in batches) == 1


def test_a_parquet_uri_is_read_too(tmp_path: Path) -> None:
    path = _basic(tmp_path / "obs.parquet")
    batches = read_observation_file(path.as_uri(), LOADED)
    assert sum(table.num_rows for _, table in batches) == 3


def test_an_unreadable_uri_is_a_file_error(tmp_path: Path) -> None:
    with pytest.raises(ObservationFileError, match="cannot read"):
        read_observation_file((tmp_path / "absent.parquet").as_uri(), LOADED)


def test_an_unknown_uri_scheme_is_a_file_error() -> None:
    with pytest.raises(ObservationFileError, match="cannot read"):
        read_observation_file("nosuch://bucket/obs.parquet", LOADED)


def test_a_uri_with_another_suffix_is_refused() -> None:
    with pytest.raises(ObservationFileError, match=r"expected a \.parquet or \.csv"):
        read_observation_file("s3://bucket/ingest/obs.json", LOADED)


SECRET_URI = "s3://AKEYID:ASECRETVALUE@bucket/x.parquet"  # test-only, obviously fake


def _refuse_every_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make opening a URI fail like pyarrow does, quoting the URI (and never touch a network)."""
    from types import SimpleNamespace

    from peyto.features import load

    def refuse(uri: str) -> Any:
        raise OSError(f"cannot open {uri}")

    fake = SimpleNamespace(FileSystem=SimpleNamespace(from_uri=refuse))
    monkeypatch.setattr(load, "pafs", fake)


def _assert_no_credentials(text: str) -> None:
    assert "AKEYID" not in text and "ASECRETVALUE" not in text


def test_credentials_in_a_uri_stay_out_of_a_read_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _refuse_every_uri(monkeypatch)
    with pytest.raises(ObservationFileError, match="cannot read") as caught:
        read_observation_file(SECRET_URI, LOADED)
    _assert_no_credentials(str(caught.value))
    assert "s3://bucket/x.parquet" in str(caught.value)


def test_credentials_in_a_uri_stay_out_of_a_suffix_error() -> None:
    with pytest.raises(ObservationFileError) as caught:
        read_observation_file("s3://AKEYID:ASECRETVALUE@bucket/x.json", LOADED)
    _assert_no_credentials(str(caught.value))


def test_credentials_in_a_uri_stay_out_of_the_command_output(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _refuse_every_uri(monkeypatch)
    monkeypatch.setenv("PEYTO_FEATURES_LOADER_DSN", "host=x")
    code = main(
        ["--dataset", "d", "--file", SECRET_URI, "--loaded-at", "2026-12-10"],
        connect=lambda dsn: FakeConn(),  # type: ignore[arg-type,return-value]
    )
    assert code == 2
    captured = capsys.readouterr()
    _assert_no_credentials(captured.out + captured.err)
