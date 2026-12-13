"""The deployment file model: defaults, rules per target, and error messages without values."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from peyto.deploy.config import ConfigError, DeployConfig, load_config

CLOUD: dict[str, Any] = {
    "version": 1,
    "name": "peyto-cloud",
    "target": "compose-cloud",
    "secrets": {"store": "file"},
    "sso": {"provider": "dex"},
    "services": {"api": {"replicas": 2}, "serve": {"replicas": 2}},
}
DEV: dict[str, Any] = {
    "version": 1,
    "name": "peyto",
    "target": "compose",
    "secrets": {"store": "none"},
    "sso": {"provider": "none"},
}
AWS: dict[str, Any] = {
    "version": 1,
    "name": "prod",
    "target": "aws",
    "secrets": {"store": "aws"},
    "sso": {"provider": "cognito"},
    "lineage": False,
    "front_door": {"host": "peyto.example.com"},
    "aws": {
        "region": "eu-central-1",
        "certificate_arn": "arn:aws:acm:eu-central-1:123456789012:certificate/abc",
    },
}


def _with(base: dict[str, Any], **changes: Any) -> dict[str, Any]:
    return {**base, **changes}


def test_a_minimal_cloud_file_gets_the_defaults() -> None:
    config = DeployConfig.model_validate(CLOUD)
    assert config.services.api.replicas == 2
    assert config.services.console.replicas == 1
    assert config.services.serve.specs == "*"
    assert config.front_door.https_port == 8443
    assert config.image.tag == "local"
    assert config.secret_namespace == "peyto/peyto-cloud"
    assert config.secret_prefix == "peyto/peyto-cloud/"


def test_units_are_listed_under_their_compose_names() -> None:
    units = DeployConfig.model_validate(CLOUD).services.units()
    assert list(units) == [
        "api",
        "serve",
        "console",
        "worker-exp",
        "worker-inf",
        "monitor",
        "mlflow",
    ]


@pytest.mark.parametrize(
    ("base", "changes", "message"),
    [
        (
            CLOUD,
            {"secrets": {"store": "aws"}},
            "secrets.store 'aws' does not work with target 'compose-cloud'",
        ),
        (
            CLOUD,
            {"sso": {"provider": "none"}},
            "sso.provider 'none' does not work with target 'compose-cloud'",
        ),
        (
            CLOUD,
            {"front_door": {"host": "peyto.example.com"}},
            "front_door.host must be peyto.localhost",
        ),
        (CLOUD, {"aws": AWS["aws"]}, "the aws section only applies to target aws"),
        (
            CLOUD,
            {"services": {"serve": {"enabled": False}}},
            "the cloud overlay always runs serve",
        ),
        (CLOUD, {"services": {"monitor": {"replicas": 2}}}, "the monitor is a singleton"),
        (CLOUD, {"lineage": False}, "compose targets always run Marquez"),
        (
            DEV,
            {"services": {"api": {"replicas": 2}}},
            "services.api.replicas > 1 needs target compose-cloud or aws",
        ),
        (AWS, {"aws": None}, "target aws needs an aws section"),
        (
            AWS,
            {"aws": {"region": "ca-central-1"}},
            "aws.certificate_arn is needed unless aws.manage_dns is true",
        ),
        (AWS, {"lineage": True}, "lineage is not deployed on aws yet"),
        (
            AWS,
            {"services": {"scheduler": "prefect"}},
            "the prefect scheduler is not deployed on aws",
        ),
        (
            AWS,
            {"front_door": {"host": "peyto.localhost"}},
            "front_door.host must be a public name",
        ),
        (
            AWS,
            {"services": {"api": {"cpu": 256, "memory": 4096}}},
            "services.api: Fargate cpu 256 takes 512 to 2048 MiB",
        ),
    ],
)
def test_settings_that_do_not_fit_the_target_are_rejected(
    base: dict[str, Any], changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        DeployConfig.model_validate(_with(base, **changes))


def test_a_bad_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="name"):
        DeployConfig.model_validate(_with(CLOUD, name="Peyto_Cloud"))


def test_unknown_keys_are_rejected_and_the_error_never_echoes_values(tmp_path: Path) -> None:
    path = tmp_path / "peyto.deploy.yaml"
    path.write_text(
        "version: 1\nname: x1\ntarget: compose\nsecrets: {store: none}\n"
        "sso: {provider: none}\npassword: hunter2\n"
    )
    with pytest.raises(ConfigError) as err:
        load_config(path)
    assert "password: Extra inputs are not permitted" in str(err.value)
    assert "hunter2" not in str(err.value)


def test_a_missing_file_and_a_non_mapping_are_config_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "absent.yaml")
    (tmp_path / "list.yaml").write_text("- 1\n")
    with pytest.raises(ConfigError, match="expected a mapping"):
        load_config(tmp_path / "list.yaml")


ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "deploy" / "examples"


@pytest.mark.parametrize("name", ["dev", "cloud", "aws"])
def test_every_example_file_is_valid(name: str) -> None:
    config = load_config(EXAMPLES / f"{name}.peyto.deploy.yaml")
    assert config.target == {"dev": "compose", "cloud": "compose-cloud", "aws": "aws"}[name]


def test_a_yaml_syntax_error_never_echoes_the_source_line(tmp_path: Path) -> None:
    path = tmp_path / "peyto.deploy.yaml"
    path.write_text("version: 1\ntoken: abc: sk-SECRETVALUE\n")
    with pytest.raises(ConfigError) as err:
        load_config(path)
    text = str(err.value)
    assert "sk-SECRETVALUE" not in text
    assert "not valid YAML" in text
    assert "line 2" in text


@pytest.mark.parametrize(
    ("section", "field", "bad"),
    [
        ("services", "serve", {"specs": "a\nPEYTO_X=1"}),
        ("services", "serve", {"specs": "a#b"}),
        ("front_door", None, {"bind": "127.0.0.1\r"}),
        ("secrets", None, {"store": "file", "dir": "sec\x07rets"}),
        ("secrets", None, {"store": "file", "dir": "secrets # x"}),
    ],
)
def test_values_written_to_the_env_file_reject_control_characters_and_hashes(
    tmp_path: Path, section: str, field: str | None, bad: dict[str, Any]
) -> None:
    import yaml

    doc = {**CLOUD}
    if field is None:
        doc[section] = {**doc.get(section, {}), **bad}
    else:
        doc[section] = {**doc[section], field: {**doc[section][field], **bad}}
    path = tmp_path / "peyto.deploy.yaml"
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ConfigError) as err:
        load_config(path)
    assert "PEYTO_X" not in str(err.value)
    assert "should match pattern" in str(err.value)


def test_aws_defaults_are_lean_and_in_canada() -> None:
    aws = DeployConfig.model_validate(_with(AWS, aws={"manage_dns": True})).aws
    assert aws is not None
    assert (aws.region, aws.certificate_arn, aws.manage_dns) == ("ca-central-1", None, True)
    assert (aws.app_db.instance_class, aws.app_db.multi_az) == ("db.t4g.micro", False)
    assert DeployConfig.model_validate(AWS).aws.manage_dns is False  # type: ignore[union-attr]


def test_postgres_version_defaults_to_16() -> None:
    aws = DeployConfig.model_validate(AWS).aws
    assert aws is not None and aws.postgres_version == "16"


@pytest.mark.parametrize("version", ["15", "9.6", "latest", ""])
def test_postgres_older_than_16_is_rejected_naming_the_field(version: str) -> None:
    aws = {**AWS["aws"], "postgres_version": version}
    with pytest.raises(ValueError, match="postgres_version"):
        DeployConfig.model_validate(_with(AWS, aws=aws))


@pytest.mark.parametrize("version", ["16", "17", "17.2"])
def test_postgres_16_and_later_are_accepted(version: str) -> None:
    aws = {**AWS["aws"], "postgres_version": version}
    assert DeployConfig.model_validate(_with(AWS, aws=aws)).aws.postgres_version == version  # type: ignore[union-attr]


@pytest.mark.parametrize("cidr", ["10.40.0.1/16", "not-a-cidr", "fd00::/8", "10.40.0.0/33"])
def test_a_bad_vpc_cidr_is_a_config_error_naming_the_field(cidr: str) -> None:
    aws = {**AWS["aws"], "vpc_cidr": cidr}
    with pytest.raises(ValueError, match="vpc_cidr"):
        DeployConfig.model_validate(_with(AWS, aws=aws))


def test_worker_drain_defaults_to_90_seconds_and_is_set_per_queue() -> None:
    config = DeployConfig.model_validate(
        {**DEV, "services": {"worker_exp": {"drain_seconds": 600}}}
    )
    assert config.services.worker_exp.drain_seconds == 600
    assert config.services.worker_exp.stop_timeout == 615
    assert config.services.worker_inf.drain_seconds == 90


def test_a_negative_drain_is_refused_naming_the_field() -> None:
    with pytest.raises(ValueError, match=r"worker_inf\.drain_seconds"):
        DeployConfig.model_validate({**DEV, "services": {"worker_inf": {"drain_seconds": -1}}})


def test_compose_has_no_drain_limit() -> None:
    config = DeployConfig.model_validate(
        {**CLOUD, "services": {"worker_exp": {"drain_seconds": 7200}}}
    )
    assert config.services.worker_exp.stop_timeout == 7215


def test_aws_accepts_a_drain_of_105_and_refuses_106() -> None:
    ok = DeployConfig.model_validate({**AWS, "services": {"worker_exp": {"drain_seconds": 105}}})
    assert ok.services.worker_exp.stop_timeout == 120
    with pytest.raises(ValueError) as exc:
        DeployConfig.model_validate({**AWS, "services": {"worker_inf": {"drain_seconds": 106}}})
    message = str(exc.value)
    assert "services.worker_inf.drain_seconds" in message
    assert "105" in message and "120" in message


AZURE: dict[str, Any] = {
    "version": 1,
    "name": "prod",
    "target": "azure",
    "secrets": {"store": "azure"},
    "sso": {"provider": "entra"},
    "azure": {
        "subscription_id": "00000000-0000-0000-0000-000000000000",
        "location": "canadacentral",
        "resource_group": "peyto-prod",
    },
}
GCP: dict[str, Any] = {
    "version": 1,
    "name": "prod",
    "target": "gcp",
    "secrets": {"store": "gcp"},
    "sso": {"provider": "google"},
    "gcp": {"project_id": "peyto-prod", "region": "northamerica-northeast1"},
}


@pytest.mark.parametrize(("base", "section"), [(AZURE, "azure"), (GCP, "gcp")])
def test_planned_targets_load_with_their_store_provider_and_section(
    base: dict[str, Any], section: str
) -> None:
    config = DeployConfig.model_validate(base)
    assert config.target == base["target"]
    assert getattr(config, section) is not None
    assert config.max_drain_seconds is None
    assert "PEYTO_DRAIN_MAX_SECONDS" not in config.drain_env()


@pytest.mark.parametrize(
    ("base", "changes", "message"),
    [
        (
            AZURE,
            {"secrets": {"store": "aws"}},
            "secrets.store 'aws' does not work with target 'azure' (use azure)",
        ),
        (
            GCP,
            {"sso": {"provider": "cognito"}},
            "sso.provider 'cognito' does not work with target 'gcp' (use google)",
        ),
        (AZURE, {"azure": None}, "target azure needs an azure section"),
        (GCP, {"gcp": None}, "target gcp needs a gcp section"),
        (AZURE, {"gcp": GCP["gcp"]}, "the gcp section only applies to target gcp"),
        (AWS, {"azure": AZURE["azure"]}, "the azure section only applies to target azure"),
        (GCP, {"aws": AWS["aws"]}, "the aws section only applies to target aws"),
        (AZURE, {"aws": AWS["aws"]}, "the aws section only applies to target aws"),
        (DEV, {"gcp": GCP["gcp"]}, "the gcp section only applies to target gcp"),
    ],
)
def test_planned_target_settings_that_do_not_fit_are_rejected(
    base: dict[str, Any], changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        DeployConfig.model_validate(_with(base, **changes))


@pytest.mark.parametrize(
    ("base", "section", "missing"),
    [(AZURE, "azure", "resource_group"), (GCP, "gcp", "region")],
)
def test_every_field_of_a_planned_section_is_required(
    base: dict[str, Any], section: str, missing: str
) -> None:
    fields = {k: v for k, v in base[section].items() if k != missing}
    with pytest.raises(ValueError, match=f"{section}.{missing}"):
        DeployConfig.model_validate(_with(base, **{section: fields}))


# --- the models section ------------------------------------------------------------------------


def _models(base: dict[str, Any], **models: Any) -> dict[str, Any]:
    return _with(base, models=models)


def _problem(raw: dict[str, Any]) -> str:
    with pytest.raises(ValueError) as err:
        DeployConfig.model_validate(raw)
    return str(err.value)


def test_models_default_inprocess() -> None:
    for raw in (DEV, CLOUD, AWS):
        models = DeployConfig.model_validate(raw).models
        assert models.executor == "inprocess" and list(models.profiles) == ["default"]
        assert models.profiles["default"].memory_mib == 2048
        assert models.run_dir_retention_hours == 24 and models.run_grace_seconds == 3600


def test_the_profile_name_pattern_matches_the_executor_port() -> None:
    from peyto.deploy.config import PROFILE_NAME
    from peyto.executor.port import PROFILE_NAME_PATTERN

    assert PROFILE_NAME == PROFILE_NAME_PATTERN


def test_docker_needs_compose_target() -> None:
    repos = ["localhost:5000/peyto/models"]
    ok = DeployConfig.model_validate(_models(DEV, executor="docker", allowed_repositories=repos))
    assert ok.models.executor == "docker"
    DeployConfig.model_validate(_models(CLOUD, executor="docker", allowed_repositories=repos))
    assert "compose targets only" in _problem(
        _models(AWS, executor="docker", allowed_repositories=repos)
    )


def test_ecs_needs_aws() -> None:
    assert "target aws only" in _problem(_models(DEV, executor="ecs"))
    DeployConfig.model_validate(_models(AWS, executor="ecs"))


def test_aws_gpu_rejected() -> None:
    gpu = {"default": {}, "gpu": {"gpu": 1, "isolated": True}}
    assert "no GPU" in _problem(_models(AWS, profiles=gpu))
    DeployConfig.model_validate(_models(DEV, profiles=gpu))


def test_aws_profile_must_fit_fargate() -> None:
    assert "takes" in _problem(_models(AWS, profiles={"default": {"cpu": 3}}))
    assert "MiB" in _problem(_models(AWS, profiles={"default": {"cpu": 1, "memory_mib": 16384}}))
    DeployConfig.model_validate(
        _models(AWS, profiles={"default": {"cpu": 0.5, "memory_mib": 2048}})
    )
    DeployConfig.model_validate(_models(DEV, profiles={"default": {"cpu": 3, "memory_mib": 99999}}))


def test_profiles_need_default() -> None:
    assert "named default" in _problem(_models(DEV, profiles={"big": {}}))
    assert "must match" in _problem(_models(DEV, profiles={"default": {}, "Big_One": {}}))


def test_nat_rejected_on_compose() -> None:
    assert "nat is for aws" in _problem(_models(DEV, network="nat"))
    DeployConfig.model_validate(_models(AWS, network="nat"))


def test_docker_needs_qualified_allowed_repositories() -> None:
    assert "at least one" in _problem(_models(DEV, executor="docker"))
    for bad in ("peyto/models", "ubuntu", "reg.io/x@sha256:abc", "reg.io/"):
        assert "fully qualified" in _problem(
            _models(DEV, executor="docker", allowed_repositories=[bad])
        )


def test_run_grace_must_stay_below_the_shortest_wall_time() -> None:
    profiles = {"default": {"wall_seconds": 600}}
    assert "run_grace_seconds" in _problem(_models(DEV, profiles=profiles))
    DeployConfig.model_validate(_models(DEV, profiles=profiles, run_grace_seconds=300))


def test_planned_targets_still_validate_with_the_default_models() -> None:
    azure = {
        "version": 1, "name": "peyto-az", "target": "azure", "secrets": {"store": "azure"},
        "sso": {"provider": "entra"},
        "azure": {"subscription_id": "s", "location": "l", "resource_group": "r"},
    }  # fmt: skip
    assert DeployConfig.model_validate(azure).models.executor == "inprocess"
    assert "target aws only" in _problem(_models(azure, executor="ecs"))
