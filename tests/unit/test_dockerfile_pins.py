"""Every base image the platform builds on is pinned by digest."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILES = ("Dockerfile", "deploy/mlflow/Dockerfile", "deploy/model-base/Dockerfile")
_IMAGE = re.compile(r"^(?:FROM|COPY --from=)\s*(?:--from=)?(\S+)", re.MULTILINE)
_DIGEST = re.compile(r"@(sha256:[0-9a-f]{64}|\$\{[A-Z_]+\})")


@pytest.mark.parametrize("path", DOCKERFILES)
def test_dockerfile_images_are_pinned_by_digest(path: str) -> None:
    text = (ROOT / path).read_text(encoding="utf-8")
    refs = [m.group(1) for m in _IMAGE.finditer(text) if m.group(1) != "scratch"]
    assert refs, path
    for ref in refs:
        assert _DIGEST.search(ref), f"{path}: {ref} is not pinned by digest"
