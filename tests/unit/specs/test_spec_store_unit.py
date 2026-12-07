"""Pure parts of spec storage: canonical hashing and YAML loading."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
import yaml

from peyto.specs.model import ForecastSpec
from peyto.specs.store import canonical_json, content_hash, load_spec_yaml


def test_load_spec_yaml_parses_doc_example(doc_dict: dict[str, Any]) -> None:
    spec = load_spec_yaml(yaml.safe_dump(doc_dict))
    assert spec.metadata.name == "entity_daily"


@pytest.mark.parametrize("text", ["- a\n- b\n", "just a string", "metadata: {name: Bad Name}"])
def test_load_spec_yaml_rejects_non_spec(text: str) -> None:
    with pytest.raises(ValueError):
        load_spec_yaml(text)


def test_content_hash_is_stable_across_key_order(spec_dict: dict[str, Any]) -> None:
    reordered = dict(reversed(list(copy.deepcopy(spec_dict).items())))
    a = ForecastSpec.model_validate(spec_dict)
    b = ForecastSpec.model_validate(reordered)
    assert content_hash(a) == content_hash(b)
    assert len(content_hash(a)) == 32


def test_content_hash_changes_with_content(spec_dict: dict[str, Any]) -> None:
    other = copy.deepcopy(spec_dict)
    other["horizon"]["steps"] += 1
    assert content_hash(ForecastSpec.model_validate(spec_dict)) != content_hash(
        ForecastSpec.model_validate(other)
    )


def test_canonical_json_is_compact_sorted_and_round_trips(spec_dict: dict[str, Any]) -> None:
    spec = ForecastSpec.model_validate(spec_dict)
    text = canonical_json(spec)
    assert ", " not in text and ": " not in text
    assert json.loads(text)["apiVersion"] == "forecast.platform/v0"
    assert ForecastSpec.model_validate(json.loads(text)) == spec
