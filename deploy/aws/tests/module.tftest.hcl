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
  # The ARN of a secret is left to the mock (a distinct random string per secret), so an
  # assertion that one unit does not see another unit's secret can fail.
  mock_resource "aws_iam_role" {
    defaults = { arn = "arn:aws:iam::123456789012:role/mock" }
  }
  mock_resource "aws_ecs_cluster" {
    defaults = { arn = "arn:aws:ecs:ca-central-1:123456789012:cluster/prod" }
  }
  mock_resource "aws_service_discovery_http_namespace" {
    defaults = { arn = "arn:aws:servicediscovery:ca-central-1:123456789012:namespace/ns-0000" }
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

run "each_unit_reads_only_its_own_secrets" {
  command = apply

  assert {
    condition = alltrue([for k, u in merge(var.services, var.one_shots) :
      toset(output.unit_secret_names[k]) == toset(values(u.secrets))
    ])
    error_message = "unit_secret_names lists exactly the secrets of each unit"
  }
  assert {
    condition = alltrue([for k, u in merge(var.services, var.one_shots) :
      toset(flatten([for st in jsondecode(aws_iam_role_policy.secrets[k].policy).Statement : st.Resource])) == toset(concat(
        [for s in values(u.secrets) : aws_secretsmanager_secret.this[s].arn],
        u.master_password == null ? [] : [local.master_secret_arn[u.master_password]],
      ))
    ])
    error_message = "an execution role may read exactly the secrets of its unit, and its RDS admin secret if it has one"
  }
  assert {
    condition = alltrue([for k, u in merge(var.services, var.one_shots) :
      alltrue([for st in jsondecode(aws_iam_role_policy.secrets[k].policy).Statement : st.Action == "secretsmanager:GetSecretValue"])
    ])
    error_message = "the only action on secrets is GetSecretValue"
  }
  assert {
    condition = alltrue([for k, td in aws_ecs_task_definition.unit :
      alltrue([for e in jsondecode(td.container_definitions)[0].environment : !can(regex("://[^@/]+:[^@/]+@", e.value))])
    ])
    error_message = "no DSN with a password in any plain environment value"
  }
  assert {
    condition = alltrue([for k, td in aws_ecs_task_definition.unit :
      alltrue([for s in jsondecode(td.container_definitions)[0].secrets : s.name == "PGPASSWORD" || s.valueFrom == aws_secretsmanager_secret.this[local.units[k].secrets[s.name]].arn])
    ])
    error_message = "every container secret is the valueFrom ARN of the slot its unit names"
  }
  assert {
    condition     = contains([for s in jsondecode(aws_ecs_task_definition.unit["migrate-app"].container_definitions)[0].secrets : s.name], "PGPASSWORD")
    error_message = "migrate-app gets the RDS-managed admin password"
  }
  assert {
    condition     = one([for s in jsondecode(aws_ecs_task_definition.unit["migrate-app"].container_definitions)[0].secrets : s.valueFrom if s.name == "PGPASSWORD"]) == "${local.master_secret_arn["app"]}:password::"
    error_message = "PGPASSWORD is the password key of the RDS secret, so RDS rotation is followed"
  }
  assert {
    condition     = one([for s in jsondecode(aws_ecs_task_definition.unit["migrate-features"].container_definitions)[0].secrets : s.valueFrom if s.name == "PGPASSWORD"]) == "${local.master_secret_arn["features"]}:password::"
    error_message = "migrate-features reads the features instance's admin secret"
  }
  assert {
    condition     = alltrue([for k, td in aws_ecs_task_definition.unit : k == "migrate-app" || k == "migrate-features" || k == "bootstrap-admin-key" || k == "bootstrap-scheduler-key" || !contains([for s in jsondecode(td.container_definitions)[0].secrets : s.name], "PGPASSWORD")])
    error_message = "only units with a master_password get the admin password"
  }
  assert {
    condition     = !contains([for s in jsondecode(aws_ecs_task_definition.unit["api"].container_definitions)[0].secrets : s.name], "PGPASSWORD")
    error_message = "services never get the admin password"
  }
}

run "placeholders_are_filled_from_the_resources" {
  command = apply

  assert {
    condition     = contains([for e in jsondecode(aws_ecs_task_definition.unit["migrate-app"].container_definitions)[0].environment : "${e.name}=${e.value}"], "PEYTO_MIGRATE_APP_DSN=postgresql://peyto_admin@${aws_db_instance.app.address}:5432/forecast_app?sslmode=require")
    error_message = "{app_db_host} is the app instance address"
  }
  assert {
    condition     = contains([for e in jsondecode(aws_ecs_task_definition.unit["serve"].container_definitions)[0].environment : "${e.name}=${e.value}"], "FEAST_PG_HOST=${aws_db_instance.features.address}")
    error_message = "{features_db_host} is the features instance address"
  }
  assert {
    condition     = contains(jsondecode(aws_ecs_task_definition.unit["mlflow"].container_definitions)[0].command, "s3://${aws_s3_bucket.artifacts.bucket}/artifacts")
    error_message = "{artifacts_bucket} is substituted in commands too"
  }
}

run "units_run_on_arm64_fargate_with_their_roles_and_logs" {
  command = apply

  assert {
    condition     = alltrue([for k, td in aws_ecs_task_definition.unit : td.network_mode == "awsvpc" && td.requires_compatibilities == toset(["FARGATE"]) && one(td.runtime_platform).cpu_architecture == "ARM64" && one(td.runtime_platform).operating_system_family == "LINUX"])
    error_message = "every task is awsvpc Fargate on ARM64 (the MLflow image has linux/arm64)"
  }
  assert {
    condition     = alltrue([for k, td in aws_ecs_task_definition.unit : td.execution_role_arn == aws_iam_role.execution[k].arn && td.task_role_arn == aws_iam_role.task[k].arn])
    error_message = "each task definition uses its own execution and task role"
  }
  assert {
    condition     = alltrue([for k, td in aws_ecs_task_definition.unit : jsondecode(td.container_definitions)[0].logConfiguration.options["awslogs-group"] == aws_cloudwatch_log_group.unit[k].name])
    error_message = "each unit logs to its own group"
  }
  assert {
    condition     = alltrue([for k, td in aws_ecs_task_definition.unit : td.cpu == tostring(local.units[k].cpu) && td.memory == tostring(local.units[k].memory)])
    error_message = "sizes come from the deployment file"
  }
}

run "services_start_at_zero_until_the_one_shots_ran" {
  command = apply

  assert {
    condition     = alltrue([for s in aws_ecs_service.unit : s.desired_count == 0])
    error_message = "first apply starts nothing (start_services = false)"
  }
  assert {
    condition     = length(setintersection(toset(keys(aws_ecs_service.unit)), toset(keys(var.one_shots)))) == 0
    error_message = "one-shots are task definitions, never services"
  }
  assert {
    condition     = toset(keys(aws_ecs_service.unit)) == toset(keys(var.services)) && toset(keys(aws_ecs_task_definition.unit)) == toset(concat(keys(var.services), keys(var.one_shots)))
    error_message = "a service per service, a task definition per unit"
  }
}

run "services_start_when_asked" {
  command = apply
  variables {
    start_services = true
  }

  assert {
    condition     = aws_ecs_service.unit["api"].desired_count == var.services["api"].replicas
    error_message = "replicas come from the deployment file"
  }
}

run "services_are_private_and_find_each_other_by_name" {
  command = apply

  assert {
    condition     = alltrue([for k, s in aws_ecs_service.unit : !one(s.network_configuration).assign_public_ip && one(s.network_configuration).security_groups == toset([aws_security_group.services.id]) && !s.enable_execute_command])
    error_message = "tasks have no public IP, sit in the services group and offer no exec shell"
  }
  assert {
    condition = alltrue([for k, u in var.services : u.port == null || (
      one(one(aws_ecs_service.unit[k].service_connect_configuration).service).port_name == k &&
      one(one(one(aws_ecs_service.unit[k].service_connect_configuration).service).client_alias).dns_name == k &&
      one(one(one(aws_ecs_service.unit[k].service_connect_configuration).service).client_alias).port == u.port
    )])
    error_message = "api:8000 and mlflow:5000 resolve as in compose"
  }
  assert {
    condition     = alltrue([for k, s in aws_ecs_service.unit : one(s.service_connect_configuration).enabled])
    error_message = "every service can reach the others (the scheduler calls api)"
  }
}

run "updates_are_gradual_and_roll_back" {
  command = apply

  assert {
    condition     = alltrue([for k, s in aws_ecs_service.unit : one(s.deployment_circuit_breaker).enable && one(s.deployment_circuit_breaker).rollback])
    error_message = "a failing deployment rolls back"
  }
  assert {
    condition     = alltrue([for k, u in var.services : u.route == null || aws_ecs_service.unit[k].deployment_minimum_healthy_percent == 100])
    error_message = "load-balanced services never drop below the desired count during a deployment"
  }
  assert {
    condition     = alltrue([for k, u in var.services : u.route == null || aws_ecs_service.unit[k].deployment_maximum_percent == 200])
    error_message = "load-balanced services start the new task before they stop the old one"
  }
  assert {
    condition     = alltrue([for k, s in aws_ecs_service.unit : s.deployment_minimum_healthy_percent == 100 && s.deployment_maximum_percent == 200])
    error_message = "every service rolls 100 to 200 percent (duplicate scheduler enqueues collapse on API idempotency keys)"
  }
}

run "workers_get_time_to_finish_their_lease" {
  command = apply

  assert {
    condition     = alltrue([for k in ["worker-exp", "worker-inf"] : jsondecode(aws_ecs_task_definition.unit[k].container_definitions)[0].stopTimeout == 120])
    error_message = "workers have 120 seconds after SIGTERM"
  }
  assert {
    condition     = alltrue([for k, u in local.units : u.stop_timeout == null || jsondecode(aws_ecs_task_definition.unit[k].container_definitions)[0].stopTimeout == u.stop_timeout])
    error_message = "stopTimeout follows the rendered stop_timeout"
  }
  assert {
    condition     = alltrue([for k, u in local.units : u.stop_timeout != null || !contains(keys(jsondecode(aws_ecs_task_definition.unit[k].container_definitions)[0]), "stopTimeout")])
    error_message = "other units keep the ECS default"
  }
}

run "the_console_trusts_only_the_alb_identity" {
  command = apply

  assert {
    condition     = contains([for e in jsondecode(aws_ecs_task_definition.unit["console"].container_definitions)[0].environment : "${e.name}=${e.value}"], "PEYTO_CONSOLE_AUTH=alb")
    error_message = "the console trusts only the ALB-signed identity on aws, never proxy headers"
  }
  assert {
    condition     = !contains([for e in jsondecode(aws_ecs_task_definition.unit["console"].container_definitions)[0].environment : e.name], "PEYTO_CONSOLE_DEFAULT_ROLE")
    error_message = "no default role: a user without a mapped Cognito group is refused"
  }
  assert {
    condition     = alltrue([for n in ["PEYTO_CONSOLE_COGNITO_ISSUER", "PEYTO_CONSOLE_COGNITO_CLIENT_ID"] : contains([for e in jsondecode(aws_ecs_task_definition.unit["console"].container_definitions)[0].environment : e.name], n)])
    error_message = "the console verifies the access token against the user pool and the ALB client"
  }
}

run "only_mlflow_may_touch_the_bucket" {
  command = apply

  assert {
    condition     = toset(keys(aws_iam_role_policy.artifacts)) == toset(["mlflow"])
    error_message = "S3 access to the artifacts is mlflow's alone"
  }
  assert {
    condition     = toset(keys(aws_iam_role_policy.ingest)) == toset(["load"])
    error_message = "only the load one-shot reads the ingest prefix"
  }
  assert {
    condition     = alltrue([for s in jsondecode(aws_iam_role_policy.ingest["load"].policy).Statement : alltrue([for a in flatten([s.Action]) : contains(["s3:GetObject", "s3:ListBucket"], a)])])
    error_message = "the load task may only read"
  }
  assert {
    condition     = alltrue([for s in jsondecode(aws_iam_role_policy.ingest["load"].policy).Statement : !contains(flatten([s.Resource]), "${aws_s3_bucket.artifacts.arn}/*")])
    error_message = "the load task sees the ingest prefix, not the whole bucket"
  }
}

run "roles_are_assumed_by_ecs_tasks_only" {
  command = apply

  assert {
    condition     = alltrue([for k, r in merge(aws_iam_role.execution, aws_iam_role.task) : jsondecode(r.assume_role_policy).Statement[0].Principal.Service == "ecs-tasks.amazonaws.com"])
    error_message = "only ECS tasks assume these roles"
  }
}
