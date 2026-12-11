# Offline suite: a mocked AWS provider, so no account, no credentials and no network call.
# Run with the rendered variables:
#   scripts/tofu -chdir=deploy/aws test -var-file=../../tests/unit/deploy/golden/aws/terraform.tfvars.json

mock_provider "aws" {
  mock_data "aws_availability_zones" {
    defaults = { names = ["ca-central-1a", "ca-central-1b", "ca-central-1d"] }
  }
  mock_resource "aws_db_instance" {
    defaults = {
      address            = "db.internal.example.com"
      master_user_secret = [{ secret_arn = "arn:aws:secretsmanager:ca-central-1:123456789012:secret:rds!db-0000", kms_key_id = "", secret_status = "active" }]
    }
  }
  mock_resource "aws_s3_bucket" {
    defaults = {
      bucket = "prod-mlflow-0000"
      arn    = "arn:aws:s3:::prod-mlflow-0000"
    }
  }
  mock_resource "aws_ecr_repository" {
    defaults = { repository_url = "123456789012.dkr.ecr.ca-central-1.amazonaws.com/peyto" }
  }
  mock_resource "aws_secretsmanager_secret" {
    defaults = { arn = "arn:aws:secretsmanager:ca-central-1:123456789012:secret:peyto/prod/x-AbCdEf" }
  }
}

run "network_keeps_data_private" {
  command = apply # mocked: no AWS call, computed values are fakes

  assert {
    condition     = length(aws_subnet.private) == var.azs && length(aws_subnet.data) == var.azs
    error_message = "one private and one data subnet per availability zone"
  }
  assert {
    condition     = alltrue([for s in concat(aws_subnet.public, aws_subnet.private, aws_subnet.data) : !s.map_public_ip_on_launch])
    error_message = "no subnet hands out public IPs"
  }
  assert {
    condition     = aws_route.private_nat.route_table_id == aws_route_table.private.id
    error_message = "private subnets leave through the NAT gateway"
  }
  assert {
    condition     = aws_vpc_security_group_ingress_rule.db_from_services.from_port == 5432 && aws_vpc_security_group_ingress_rule.db_from_services.referenced_security_group_id == aws_security_group.services.id
    error_message = "only the services reach Postgres"
  }
}

run "egress_is_explicit_and_narrow" {
  command = apply

  assert {
    condition     = aws_vpc_security_group_egress_rule.alb_https.from_port == 443 && aws_vpc_security_group_egress_rule.alb_https.cidr_ipv4 == "0.0.0.0/0"
    error_message = "the ALB reaches Cognito over HTTPS"
  }
  assert {
    condition     = toset(keys(aws_vpc_security_group_egress_rule.alb_to_services)) == toset([for k, u in var.services : k if u.route != null])
    error_message = "the ALB reaches each routed service, and nothing else"
  }
  assert {
    condition     = alltrue([for k, r in aws_vpc_security_group_egress_rule.alb_to_services : r.from_port == var.services[k].port && r.referenced_security_group_id == aws_security_group.services.id])
    error_message = "ALB egress goes to the service port in the services group"
  }
  assert {
    condition     = aws_vpc_security_group_egress_rule.services_https.from_port == 443 && aws_vpc_security_group_egress_rule.services_https.cidr_ipv4 == "0.0.0.0/0"
    error_message = "services reach AWS APIs over HTTPS"
  }
  assert {
    condition     = aws_vpc_security_group_egress_rule.services_to_db.from_port == 5432 && aws_vpc_security_group_egress_rule.services_to_db.referenced_security_group_id == aws_security_group.db.id
    error_message = "services reach Postgres in the db group only"
  }
  assert {
    condition     = aws_vpc_security_group_egress_rule.services_to_self.ip_protocol == "-1" && aws_vpc_security_group_egress_rule.services_to_self.referenced_security_group_id == aws_security_group.services.id
    error_message = "services reach each other (Service Connect)"
  }
}

run "databases_are_private_encrypted_and_tls_only" {
  command = apply

  assert {
    condition     = !aws_db_instance.app.publicly_accessible && aws_db_instance.app.storage_encrypted && aws_db_instance.app.manage_master_user_password
    error_message = "app database: private, encrypted, RDS-managed admin password"
  }
  assert {
    condition     = !aws_db_instance.features.publicly_accessible && aws_db_instance.features.storage_encrypted && aws_db_instance.features.manage_master_user_password
    error_message = "features database: private, encrypted, RDS-managed admin password"
  }
  assert {
    condition     = aws_db_instance.features.db_name == "peyto_features" && aws_db_instance.app.db_name == "forecast_app"
    error_message = "two instances per the storage topology decision"
  }
  assert {
    condition     = one([for p in aws_db_parameter_group.main.parameter : p.value if p.name == "rds.force_ssl"]) == "1"
    error_message = "Postgres refuses non-TLS connections"
  }
  assert {
    condition     = aws_db_instance.app.vpc_security_group_ids == toset([aws_security_group.db.id]) && aws_db_instance.features.vpc_security_group_ids == toset([aws_security_group.db.id])
    error_message = "databases sit in the db security group"
  }
  assert {
    condition     = aws_db_instance.app.instance_class == var.app_db.instance_class && aws_db_instance.features.multi_az == var.features_db.multi_az
    error_message = "sizes come from the deployment file"
  }
  assert {
    condition     = aws_db_instance.app.deletion_protection == var.deletion_protection && aws_db_instance.app.backup_retention_period == 7
    error_message = "deletion protection follows the variable, backups are kept 7 days"
  }
}

run "the_engine_version_comes_from_postgres_version" {
  command = apply

  assert {
    condition     = aws_db_instance.app.engine_version == var.postgres_version && aws_db_instance.features.engine_version == var.postgres_version
    error_message = "both instances run the rendered postgres_version"
  }
  assert {
    condition     = aws_db_parameter_group.main.family == "postgres16"
    error_message = "the parameter group family follows the major version"
  }
}

run "a_newer_minor_version_moves_the_parameter_group_family" {
  command = apply
  variables {
    postgres_version = "17.2"
  }

  assert {
    condition     = aws_db_instance.app.engine_version == "17.2" && aws_db_parameter_group.main.family == "postgres17"
    error_message = "17.2 means engine 17.2 and family postgres17"
  }
}

run "postgres_older_than_16_is_refused" {
  command = plan
  variables {
    postgres_version = "15"
  }
  expect_failures = [var.postgres_version]
}

run "artifacts_bucket_is_private" {
  command = apply

  assert {
    condition     = aws_s3_bucket_public_access_block.artifacts.block_public_acls && aws_s3_bucket_public_access_block.artifacts.block_public_policy && aws_s3_bucket_public_access_block.artifacts.ignore_public_acls && aws_s3_bucket_public_access_block.artifacts.restrict_public_buckets
    error_message = "the artifact bucket blocks public access"
  }
  assert {
    condition     = one(aws_s3_bucket_server_side_encryption_configuration.artifacts.rule).apply_server_side_encryption_by_default[0].sse_algorithm == "aws:kms"
    error_message = "objects are encrypted with KMS"
  }
  assert {
    condition     = one(aws_s3_bucket_versioning.artifacts.versioning_configuration).status == "Enabled"
    error_message = "versioning is on"
  }
  assert {
    condition     = strcontains(aws_s3_bucket_policy.artifacts.policy, "aws:SecureTransport")
    error_message = "plain HTTP is denied"
  }
}

run "image_repositories_are_immutable_and_scanned" {
  command = apply

  assert {
    condition     = aws_ecr_repository.platform.image_tag_mutability == "IMMUTABLE" && aws_ecr_repository.mlflow.image_tag_mutability == "IMMUTABLE"
    error_message = "a pushed tag never changes"
  }
  assert {
    condition     = aws_ecr_repository.platform.image_scanning_configuration[0].scan_on_push && aws_ecr_repository.mlflow.image_scanning_configuration[0].scan_on_push
    error_message = "images are scanned on push"
  }
  assert {
    condition     = local.image.platform == "${aws_ecr_repository.platform.repository_url}:${var.image_tag}" && local.image.mlflow == "${aws_ecr_repository.mlflow.repository_url}:${var.mlflow_image_tag}"
    error_message = "images come from the module's repositories when image_repository is null"
  }
}

run "an_image_repository_overrides_the_platform_image_only" {
  command = apply
  variables {
    image_repository = "registry.example.com/peyto"
  }

  assert {
    condition     = local.image.platform == "registry.example.com/peyto:${var.image_tag}" && local.image.mlflow == "${aws_ecr_repository.mlflow.repository_url}:${var.mlflow_image_tag}"
    error_message = "image_repository replaces the platform repository"
  }
}

run "every_unit_logs_to_its_own_group" {
  command = apply

  assert {
    condition     = toset(keys(aws_cloudwatch_log_group.unit)) == toset(concat(keys(var.services), keys(var.one_shots)))
    error_message = "one log group per service and one-shot"
  }
  assert {
    condition     = alltrue([for k, g in aws_cloudwatch_log_group.unit : g.name == "/peyto/${var.name}/${k}" && g.retention_in_days == 30])
    error_message = "/peyto/<name>/<unit>, kept 30 days"
  }
}

run "one_empty_secret_per_rendered_name" {
  command = apply

  assert {
    condition     = toset(keys(aws_secretsmanager_secret.this)) == toset(var.secret_names)
    error_message = "every rendered secret name exists, nothing else"
  }
  assert {
    condition     = alltrue([for k, s in aws_secretsmanager_secret.this : s.name == "${var.secret_prefix}${k}"])
    error_message = "secret names are <prefix><name>"
  }
}

run "outputs_name_the_endpoints_for_peyto_secrets" {
  command = apply

  assert {
    condition     = output.app_db_address == aws_db_instance.app.address && output.features_db_address == aws_db_instance.features.address
    error_message = "peyto-secrets reads both database addresses"
  }
  assert {
    condition     = output.ingest_uri == "s3://${aws_s3_bucket.artifacts.bucket}/ingest/"
    error_message = "the load one-shot reads from the ingest prefix"
  }
}
