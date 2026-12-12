"""Content and config hashes of the fixture specs are pinned: a new optional spec field must not
change the hash (and so the stored version) of a spec that does not use it."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from peyto.specs.model import ForecastSpec
from peyto.specs.store import config_hash, content_hash

RETRAIN = [{"name": "weekly", "strategy": "full", "cron": "0 3 * * 0", "window": "90d"}]


def _variants(spec_dict: dict[str, Any], doc_dict: dict[str, Any]) -> dict[str, dict[str, Any]]:
    with_retrain = copy.deepcopy(spec_dict)
    with_retrain["retrain"] = RETRAIN
    with_quantiles = copy.deepcopy(spec_dict)
    with_quantiles["model"]["quantiles"] = [0.05, 0.5, 0.95]
    return {
        "spec": spec_dict,
        "doc": doc_dict,
        "retrain": with_retrain,
        "quantiles": with_quantiles,
    }


PINNED: dict[str, tuple[str, str]] = {
    "spec": (
        "740bbfb1ff25471c4c0ef5b35c0589ba86547c97b3a64d2ef564d0bf9d7cba45",
        "63603c12c9d9b0368914a81546f470ee28f020c551125aaf5f9577a0b226dc67",
    ),
    "doc": (
        "a1ba775c59277864d90f9f00f4f0ee23e73d0fcab7c3c8678e0e3a6822fc7772",
        "99dbc0cdf54c76e72bac651a2ccd417c064571407c96960db3ccd19e8928930b",
    ),
    "retrain": (
        "ed8828b2135a6be7179054daf41042340c0c241f78fec7dfc153230a7abb7188",
        "63603c12c9d9b0368914a81546f470ee28f020c551125aaf5f9577a0b226dc67",
    ),
    "quantiles": (
        "64a451414927eb26a01983b50a94f92a5b08b56313d068a28d48edef113c8a50",
        "442adac71837df859452f62361ddaae2187765fadb05559918a1eabc404159ac",
    ),
}


@pytest.mark.parametrize("name", sorted(PINNED))
def test_fixture_spec_hashes_are_pinned(
    name: str, spec_dict: dict[str, Any], doc_dict: dict[str, Any]
) -> None:
    spec = ForecastSpec.model_validate(_variants(spec_dict, doc_dict)[name])
    assert (content_hash(spec).hex(), config_hash(spec)) == PINNED[name]


IMAGE = f"registry.example.com/peyto/models@sha256:{'a' * 64}"


def _hashes(model_update: dict[str, Any], spec_dict: dict[str, Any]) -> tuple[str, str]:
    spec = ForecastSpec.model_validate(
        {**spec_dict, "model": {**spec_dict["model"], **model_update}}
    )
    return content_hash(spec).hex(), config_hash(spec)


def test_image_enters_config_hash_when_set(spec_dict: dict[str, Any]) -> None:
    assert _hashes({"image": IMAGE}, spec_dict) != _hashes({}, spec_dict)
    other = IMAGE.replace("a" * 64, "b" * 64)
    assert _hashes({"image": IMAGE}, spec_dict) != _hashes({"image": other}, spec_dict)


def test_compute_default_is_omitted(spec_dict: dict[str, Any]) -> None:
    spec = ForecastSpec.model_validate(spec_dict)
    assert "compute" not in spec.model.model_dump(mode="json")
    assert "image" not in spec.model.model_dump(mode="json")
    assert _hashes({"compute": "default"}, spec_dict) == _hashes({}, spec_dict)
    assert spec.model.compute == "default"


def test_non_default_compute_enters_hash(spec_dict: dict[str, Any]) -> None:
    assert _hashes({"compute": "big-memory"}, spec_dict) != _hashes({}, spec_dict)
    dumped = ForecastSpec.model_validate(
        {**spec_dict, "model": {**spec_dict["model"], "compute": "big-memory", "image": IMAGE}}
    ).model.model_dump(mode="json")
    assert (dumped["compute"], dumped["image"]) == ("big-memory", IMAGE)


@pytest.mark.parametrize(
    "bad",
    [
        "peyto/models@sha256:" + "a" * 64,
        "registry.example.com/peyto/models:latest",
        "registry.example.com/peyto/models@sha256:short",
    ],
)
def test_image_must_be_registry_qualified_digest(bad: str, spec_dict: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="image"):
        _hashes({"image": bad}, spec_dict)


def test_compute_name_must_be_a_slug(spec_dict: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="compute"):
        _hashes({"compute": "Big Memory"}, spec_dict)
