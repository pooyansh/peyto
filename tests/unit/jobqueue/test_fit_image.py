"""The image a chain's fit steps run in is part of their payloads, and only theirs."""

from __future__ import annotations

from peyto.jobqueue.chains import with_fit_image

IMAGE = f"registry.example.com/peyto/models@sha256:{'a' * 64}"


def test_fit_steps_share_the_image_and_other_steps_do_not_get_it() -> None:
    steps = ["materialize", "backtest", "train", "predict"]
    got = with_fit_image({}, steps, IMAGE)
    assert got["backtest"] == got["train"] == {"fit_image": IMAGE}
    assert "predict" not in got and "materialize" not in got


def test_existing_payload_keys_are_kept() -> None:
    payload = {"retrain": True, "strategy": "full"}
    got = with_fit_image({"backtest": payload, "train": payload}, ["backtest", "train"], IMAGE)
    assert got["train"] == {**payload, "fit_image": IMAGE}
    assert payload == {"retrain": True, "strategy": "full"}  # the caller's dict is untouched


def test_no_image_leaves_the_payloads_alone() -> None:
    payloads = {"train": {"strategy": "full"}}
    assert with_fit_image(payloads, ["train"], None) is payloads
