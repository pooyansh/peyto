"""deploy/aws: fmt, validate and the offline `tofu test` suite, fed with the golden tfvars.

OpenTofu runs from a container through ``scripts/tofu`` (no local install). The tests skip when
Docker is not available. Nothing here uses AWS credentials: ``mock_provider`` never needs them.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
MODULE = ROOT / "deploy" / "aws"
GOLDEN_DIR = ROOT / "tests" / "unit" / "deploy" / "golden"
GOLDEN = GOLDEN_DIR / "aws" / "terraform.tfvars.json"
GOLDEN_ECS = GOLDEN_DIR / "aws-ecs" / "terraform.tfvars.json"
WRAPPER = ROOT / "scripts" / "tofu"
CHDIR = "-chdir=deploy/aws"


def _docker_ready() -> bool:
    docker = shutil.which("docker")
    if docker is None:
        return False
    try:
        probe = subprocess.run([docker, "info"], capture_output=True, check=False, timeout=180)
    except subprocess.TimeoutExpired:  # a busy daemon (parallel suites) is not a missing one
        return False
    return probe.returncode == 0


needs_tofu = pytest.mark.skipif(
    not _docker_ready(),
    reason="Docker is not available (scripts/tofu runs OpenTofu in a container)",
)


def _tofu(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(WRAPPER), CHDIR, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture(scope="module")
def initialised() -> None:
    done = _tofu("init", "-backend=false", "-input=false")
    assert done.returncode == 0, done.stderr


@needs_tofu
def test_files_are_formatted(initialised: None) -> None:
    done = _tofu("fmt", "-check", "-recursive")
    assert done.returncode == 0, done.stdout


@needs_tofu
def test_the_module_validates(initialised: None) -> None:
    done = _tofu("validate")
    assert done.returncode == 0, done.stdout + done.stderr


@needs_tofu
def test_the_offline_suite_passes_with_the_rendered_variables(initialised: None) -> None:
    var_file = os.path.relpath(GOLDEN, MODULE)  # relative to -chdir, inside the container too
    done = _tofu("test", f"-var-file={var_file}")
    assert done.returncode == 0, done.stdout + done.stderr


@needs_tofu
def test_the_offline_suite_passes_with_models_on(initialised: None) -> None:
    var_file = os.path.relpath(GOLDEN_ECS, MODULE)
    done = _tofu("test", f"-var-file={var_file}")
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("golden", [GOLDEN, GOLDEN_ECS], ids=["aws", "aws-ecs"])
def test_every_rendered_key_is_a_declared_variable(golden: Path) -> None:
    declared = set(re.findall(r'(?m)^variable "([a-z_]+)"', (MODULE / "variables.tf").read_text()))
    rendered = set(json.loads(golden.read_text()))
    assert rendered <= declared, sorted(rendered - declared)


def _module_text() -> str:
    return "\n".join(p.read_text() for p in sorted(MODULE.glob("*.tf")))


def test_no_secret_value_can_enter_state() -> None:
    text = _module_text()
    assert text, "deploy/aws has no .tf files"
    for forbidden in ("aws_secretsmanager_secret_version", "random_password"):
        assert forbidden not in text, forbidden
    # `password =` or `master_password =` as an attribute; `manage_master_user_password = true`
    # (RDS-managed) must stay allowed, and so must the `master_password = string` field of the
    # unit variable type (a name of a secret slot, not a value).
    assert not re.search(r"(?m)^\s*(master_)?password\s*=(?!\s*string\b)", text), "a password"


def test_the_data_route_table_has_no_route_out() -> None:
    text = _module_text()
    assert 'resource "aws_route_table" "data"' in text
    blocks = re.findall(r'resource "aws_route" "[^"]+" \{.*?\n\}', text, flags=re.S)
    assert blocks, "no aws_route resources found"
    for block in blocks:
        assert "aws_route_table.data" not in block, block


def test_opentofu_working_files_are_git_ignored() -> None:
    done = subprocess.run(
        [
            "git",
            "check-ignore",
            "deploy/aws/.terraform/x",
            "a.tfstate",
            "a.tfstate.backup",
            "a.tfplan",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0 and len(done.stdout.split()) == 4
