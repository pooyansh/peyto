"""Port value objects."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime

import pytest

from peyto.registry import ModelVersion, RegistrationManifest, validate_alias


def test_to_tags_contains_lineage_and_pending_gate() -> None:
    manifest = RegistrationManifest(
        run_id="r1",
        spec_name="s",
        spec_version=4,
        spec_hash="h",
        plugin="p",
        plugin_version="1",
        feast_repo_sha="sha",
        image_tag="img",
        params={},
        backtest_run_id="bt",
    )
    assert manifest.to_tags() == {
        "spec_name": "s",
        "spec_hash": "h",
        "plugin": "p",
        "plugin_version": "1",
        "feast_repo_sha": "sha",
        "backtest_run_id": "bt",
        "gate": "pending",
        "spec_version": "4",
        "image_tag": "img",
        "platform_run_id": "r1",
    }


def test_model_version_rejects_zero_number_and_naive_datetime() -> None:
    with pytest.raises(ValueError, match="number"):
        ModelVersion("m", 0, "r", {}, (), datetime(2026, 1, 1, tzinfo=UTC))
    with pytest.raises(ValueError, match="aware"):
        ModelVersion("m", 1, "r", {}, (), datetime(2026, 1, 1))


def test_validate_alias_accepts_good_names() -> None:
    assert validate_alias("champion_2") == "champion_2"


def test_to_tags_includes_spec_name() -> None:
    from contract import make_manifest

    assert make_manifest().to_tags()["spec_name"] == "demo"


def _manifest(**changes: object) -> RegistrationManifest:
    base = RegistrationManifest(
        run_id="r1",
        spec_name="s",
        spec_version=4,
        spec_hash="h",
        plugin="p",
        plugin_version="1",
        feast_repo_sha="sha",
        image_tag="img",
    )
    return dataclasses.replace(base, **changes)  # type: ignore[arg-type]


def test_model_image_tag_only_when_set() -> None:
    assert "model_image" not in _manifest().to_tags()
    assert "python" not in _manifest().to_tags()
    ref = f"registry.example.com/peyto/models@sha256:{'a' * 64}"
    tags = _manifest(model_image=ref, python="3.12.4").to_tags()
    assert (tags["model_image"], tags["python"]) == (ref, "3.12.4")
    assert tags["image_tag"] == "img"  # the platform image tag stays what it was
