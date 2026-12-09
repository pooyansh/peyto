"""Tests for dependency capture and deps_hash functionality."""

from __future__ import annotations

import hashlib

from peyto.registry.deps import capture_requirements, compute_deps_hash


def test_capture_requirements_returns_sorted_tuple() -> None:
    """capture_requirements returns a sorted tuple of name==version strings."""
    requirements = capture_requirements()
    assert isinstance(requirements, tuple)
    assert len(requirements) > 0
    # Check that it's sorted
    assert list(requirements) == sorted(requirements)
    # Check that each entry is in name==version format
    for req in requirements:
        assert "==" in req
        name, version = req.split("==", 1)
        assert len(name) > 0
        assert len(version) > 0


def test_compute_deps_hash_returns_sha256_hex() -> None:
    """compute_deps_hash returns a sha256 hex digest."""
    requirements = ("numpy==2.0.0", "pandas==2.1.0")
    deps_hash = compute_deps_hash(requirements)
    assert isinstance(deps_hash, str)
    assert len(deps_hash) == 64  # sha256 hex digest length
    # Verify it's a valid hex string
    int(deps_hash, 16)


def test_compute_deps_hash_is_deterministic() -> None:
    """Same requirements produce the same hash."""
    requirements = ("numpy==2.0.0", "pandas==2.1.0")
    hash1 = compute_deps_hash(requirements)
    hash2 = compute_deps_hash(requirements)
    assert hash1 == hash2


def test_compute_deps_hash_differs_for_different_requirements() -> None:
    """Different requirements produce different hashes."""
    requirements1 = ("numpy==2.0.0", "pandas==2.1.0")
    requirements2 = ("numpy==2.0.0", "pandas==2.2.0")
    hash1 = compute_deps_hash(requirements1)
    hash2 = compute_deps_hash(requirements2)
    assert hash1 != hash2


def test_compute_deps_hash_matches_manual_computation() -> None:
    """compute_deps_hash matches manual sha256 computation."""
    requirements = ("numpy==2.0.0", "pandas==2.1.0")
    expected = hashlib.sha256("\n".join(requirements).encode("utf-8")).hexdigest()
    actual = compute_deps_hash(requirements)
    assert actual == expected


def test_capture_requirements_includes_peyto() -> None:
    """capture_requirements includes peyto itself."""
    requirements = capture_requirements()
    peyto_reqs = [r for r in requirements if r.startswith("peyto==")]
    assert len(peyto_reqs) == 1
    assert peyto_reqs[0].startswith("peyto==")
