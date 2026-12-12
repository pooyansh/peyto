"""Targets azure and gcp are planned: they validate, but rendering stops with one message."""

from __future__ import annotations

import pytest

from peyto.deploy.config import DeployConfig
from peyto.deploy.render import RenderError, render

PLANNED: dict[str, dict[str, object]] = {
    "azure": {
        "secrets": {"store": "azure"},
        "sso": {"provider": "entra"},
        "azure": {"subscription_id": "sub", "location": "canadacentral", "resource_group": "rg"},
    },
    "gcp": {
        "secrets": {"store": "gcp"},
        "sso": {"provider": "google"},
        "gcp": {"project_id": "proj", "region": "northamerica-northeast1"},
    },
}


def planned_config(target: str) -> DeployConfig:
    return DeployConfig.model_validate(
        {"version": 1, "name": "prod", "target": target, **PLANNED[target]}
    )


@pytest.mark.parametrize("target", ["azure", "gcp"])
def test_render_of_a_planned_target_names_the_target_and_the_plan(target: str) -> None:
    with pytest.raises(RenderError) as exc:
        render(planned_config(target))
    message = str(exc.value)
    assert f"target {target} is planned (I-41)" in message
    assert "no renderer yet" in message
    assert "compose, compose-cloud or aws" in message
