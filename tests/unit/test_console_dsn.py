"""Read-only connection settings merged into a user-supplied DSN."""

from __future__ import annotations

from peyto.console.app import connection_kwargs


def test_existing_options_are_preserved_and_read_only_appended() -> None:
    kw = connection_kwargs("postgresql://u@h:5432/db?options=-c%20search_path%3Dcore")
    assert kw["options"].startswith("-c search_path=core ")
    assert "default_transaction_read_only=on" in kw["options"]
    assert "statement_timeout=5000" in kw["options"]
    assert kw["host"] == "h" and kw["dbname"] == "db" and kw["user"] == "u"


def test_dsn_without_options_gets_only_the_read_only_options() -> None:
    kw = connection_kwargs("host=h dbname=db")
    assert kw["options"] == "-c default_transaction_read_only=on -c statement_timeout=5000"
