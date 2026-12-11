"""The image carries what a service needs when no compose bind mount provides it."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_image_holds_the_monitor_rules_for_ecs() -> None:
    lines = (ROOT / "Dockerfile").read_text().splitlines()
    assert "COPY deploy/monitoring.yaml /etc/peyto/monitoring.yaml" in lines


def test_the_monitor_rules_hold_no_secret_or_host_value() -> None:
    text = (ROOT / "deploy" / "monitoring.yaml").read_text()
    assert "webhook: ${PEYTO_ALERT_WEBHOOK:-}" in text  # the only deployment value, from env
    code = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    assert not [ln for ln in code if "://" in ln or "password" in ln.lower()]
