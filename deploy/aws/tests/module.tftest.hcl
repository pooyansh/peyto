# Offline suite: a mocked AWS provider, so no account, no credentials and no network call.
# Run with the rendered variables:
#   scripts/tofu -chdir=deploy/aws test -var-file=../../tests/unit/deploy/golden/aws/terraform.tfvars.json

mock_provider "random" {}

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
  mock_data "aws_caller_identity" {
    defaults = { account_id = "123456789012" }
  }
  mock_resource "aws_lb" {
    defaults = {
      arn      = "arn:aws:elasticloadbalancing:ca-central-1:123456789012:loadbalancer/app/prod-alb/0000"
      dns_name = "prod-alb-0000.ca-central-1.elb.amazonaws.com"
      zone_id  = "ZALBZONE0000"
    }
  }
  mock_resource "aws_lb_listener" {
    defaults = { arn = "arn:aws:elasticloadbalancing:ca-central-1:123456789012:listener/app/prod-alb/0000/1111" }
  }
  mock_resource "aws_lb_target_group" {
    defaults = { arn = "arn:aws:elasticloadbalancing:ca-central-1:123456789012:targetgroup/prod-x/0000" }
  }
  mock_resource "aws_cognito_user_pool" {
    defaults = {
      id  = "ca-central-1_AbCdEfGhI"
      arn = "arn:aws:cognito-idp:ca-central-1:123456789012:userpool/ca-central-1_AbCdEfGhI"
    }
  }
  mock_resource "aws_acm_certificate" {
    defaults = {
      arn = "arn:aws:acm:ca-central-1:123456789012:certificate/11111111-1111-1111-1111-111111111111"
      domain_validation_options = [{
        domain_name           = "peyto.example.com"
        resource_record_name  = "_abc.peyto.example.com."
        resource_record_type  = "CNAME"
        resource_record_value = "_def.acm-validations.aws."
      }]
    }
  }
  mock_resource "aws_route53_zone" {
    defaults = {
      zone_id      = "ZDOMAIN0000"
      name_servers = ["ns-1.example.net", "ns-2.example.org"]
    }
  }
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

# Every mocked security group would otherwise get the same random id, which hides a rule that
# names the wrong group; the golden units get distinct ones.
override_resource {
  target = aws_security_group.unit["api"]
  values = { id = "sg-api" }
}
override_resource {
  target = aws_security_group.unit["console"]
  values = { id = "sg-console" }
}
override_resource {
  target = aws_security_group.unit["mlflow"]
  values = { id = "sg-mlflow" }
}
override_resource {
  target = aws_security_group.unit["monitor"]
  values = { id = "sg-monitor" }
}
override_resource {
  target = aws_security_group.unit["scheduler"]
  values = { id = "sg-scheduler" }
}
override_resource {
  target = aws_security_group.unit["serve"]
  values = { id = "sg-serve" }
}
override_resource {
  target = aws_security_group.unit["worker-exp"]
  values = { id = "sg-worker-exp" }
}
override_resource {
  target = aws_security_group.unit["worker-inf"]
  values = { id = "sg-worker-inf" }
}
override_resource {
  target = aws_security_group.one_shots
  values = { id = "sg-one-shots" }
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
    condition     = alltrue([for k, r in aws_vpc_security_group_ingress_rule.db_from_unit : r.from_port == 5432 && r.referenced_security_group_id == aws_security_group.unit[k].id && r.security_group_id == aws_security_group.db.id])
    error_message = "Postgres admits the groups of the units that use it, on 5432 only"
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
    condition     = alltrue([for k, r in aws_vpc_security_group_egress_rule.alb_to_services : r.from_port == var.services[k].port && r.referenced_security_group_id == aws_security_group.unit[k].id])
    error_message = "ALB egress goes to the service port in the service's own group"
  }
  assert {
    condition     = alltrue([for k, r in aws_vpc_security_group_egress_rule.unit_https : r.from_port == 443 && r.to_port == 443 && r.cidr_ipv4 == "0.0.0.0/0" && r.security_group_id == aws_security_group.unit[k].id]) && toset(keys(aws_vpc_security_group_egress_rule.unit_https)) == toset(keys(var.services))
    error_message = "every service reaches AWS APIs over HTTPS"
  }
  assert {
    condition     = aws_vpc_security_group_egress_rule.one_shots_https.from_port == 443 && aws_vpc_security_group_egress_rule.one_shots_to_db.from_port == 5432 && aws_vpc_security_group_egress_rule.one_shots_to_db.referenced_security_group_id == aws_security_group.db.id
    error_message = "one-shots reach AWS APIs and Postgres"
  }
  assert {
    condition     = alltrue([for k, r in aws_vpc_security_group_egress_rule.unit_to_db : r.from_port == 5432 && r.to_port == 5432 && r.referenced_security_group_id == aws_security_group.db.id])
    error_message = "units reach Postgres in the db group only"
  }
}

run "services_are_isolated_from_each_other" {
  command = apply

  assert {
    condition     = toset(keys(aws_security_group.unit)) == toset(keys(var.services)) && length(distinct([for k, g in aws_security_group.unit : g.id])) == length(var.services)
    error_message = "one security group per service"
  }
  assert {
    condition     = alltrue([for r in concat(values(aws_vpc_security_group_ingress_rule.unit_from_alb), values(aws_vpc_security_group_ingress_rule.unit_from_unit)) : r.ip_protocol == "tcp" && r.from_port == r.to_port && r.from_port > 0])
    error_message = "no all-protocol or port-range ingress between services"
  }
  assert {
    condition     = alltrue([for k, r in aws_vpc_security_group_ingress_rule.unit_from_unit : r.referenced_security_group_id != r.security_group_id])
    error_message = "a group does not admit itself"
  }
  assert {
    condition = alltrue([
      for e in ["api->mlflow", "monitor->mlflow", "serve->mlflow", "worker-exp->mlflow", "worker-inf->mlflow", "scheduler->api"] :
      contains(keys(aws_vpc_security_group_ingress_rule.unit_from_unit), e) && contains(keys(aws_vpc_security_group_egress_rule.unit_to_unit), e)
    ])
    error_message = "the real callers (MLflow clients, the scheduler's API) have a rule on both sides"
  }
  assert {
    condition     = toset(keys(aws_vpc_security_group_ingress_rule.unit_from_unit)) == toset(["api->mlflow", "monitor->mlflow", "serve->mlflow", "worker-exp->mlflow", "worker-inf->mlflow", "scheduler->api"])
    error_message = "nothing else may call another service (console, scheduler to MLflow, workers to the API, and so on)"
  }
  assert {
    condition     = alltrue([for k, r in aws_vpc_security_group_ingress_rule.unit_from_unit : r.from_port == var.services[split("->", k)[1]].port])
    error_message = "a caller reaches the port of the service it calls"
  }
  assert {
    condition     = toset(keys(aws_vpc_security_group_ingress_rule.unit_from_alb)) == toset(keys(local.routed_services)) && alltrue([for k, r in aws_vpc_security_group_ingress_rule.unit_from_alb : r.referenced_security_group_id == aws_security_group.alb.id && r.from_port == var.services[k].port])
    error_message = "the ALB reaches each routed service on its port"
  }
  assert {
    condition     = !contains(keys(aws_vpc_security_group_egress_rule.unit_to_db), "scheduler") && !contains(keys(aws_vpc_security_group_ingress_rule.db_from_unit), "scheduler")
    error_message = "the scheduler talks to the API and has no route to Postgres"
  }
  assert {
    condition     = toset(keys(aws_vpc_security_group_ingress_rule.db_from_unit)) == toset(["api", "console", "mlflow", "monitor", "serve", "worker-exp", "worker-inf"])
    error_message = "Postgres admits the services that hold a database secret"
  }
  assert {
    condition     = alltrue([for r in values(aws_vpc_security_group_egress_rule.unit_to_unit) : r.ip_protocol == "tcp"])
    error_message = "service-to-service egress is TCP on the callee's port"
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
    condition     = alltrue([for k, s in aws_ecs_service.unit : !one(s.network_configuration).assign_public_ip && one(s.network_configuration).security_groups == toset([aws_security_group.unit[k].id]) && !s.enable_execute_command])
    error_message = "tasks have no public IP, sit in their own service group and offer no exec shell"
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
    condition     = alltrue([for k, u in var.services : u.route == null || aws_ecs_service.unit[k].health_check_grace_period_seconds == 60])
    error_message = "a new load-balanced task has 60 seconds before the ALB health check counts"
  }
  assert {
    condition     = alltrue([for k, s in aws_ecs_service.unit : k == "scheduler" || (s.deployment_minimum_healthy_percent == 100 && s.deployment_maximum_percent == 200)])
    error_message = "every service but the scheduler rolls 100 to 200 percent"
  }
  assert {
    condition     = aws_ecs_service.unit["scheduler"].deployment_minimum_healthy_percent == 0 && aws_ecs_service.unit["scheduler"].deployment_maximum_percent == 100
    error_message = "the builtin scheduler is stopped before its replacement starts, so two never run at once"
  }
  assert {
    condition     = alltrue([for k in ["worker-exp", "worker-inf"] : aws_ecs_service.unit[k].deployment_minimum_healthy_percent == 100 && aws_ecs_service.unit[k].deployment_maximum_percent == 200])
    error_message = "workers keep 100 to 200 percent (the queue lease makes two safe)"
  }
}

run "workers_get_time_to_finish_their_lease" {
  command = apply

  assert {
    condition     = alltrue([for k in ["worker-exp", "worker-inf"] : jsondecode(aws_ecs_task_definition.unit[k].container_definitions)[0].stopTimeout == 105])
    error_message = "workers have drain_seconds (90) + 15 seconds after SIGTERM"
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

run "role_trust_is_scoped_to_this_accounts_ecs_tasks" {
  command = apply

  assert {
    condition = alltrue([
      for k, r in aws_iam_role.task :
      jsondecode(r.assume_role_policy).Statement[0].Condition.StringEquals["aws:SourceAccount"] == "123456789012" &&
      jsondecode(r.assume_role_policy).Statement[0].Condition.ArnLike["aws:SourceArn"] == "arn:aws:ecs:${var.region}:123456789012:*"
    ])
    error_message = "every task role trusts ECS only for this account (aws:SourceAccount) and region (aws:SourceArn)"
  }
  assert {
    condition = alltrue([
      for k, r in aws_iam_role.execution :
      jsondecode(r.assume_role_policy).Statement[0].Condition.StringEquals["aws:SourceAccount"] == "123456789012" &&
      !can(jsondecode(r.assume_role_policy).Statement[0].Condition.ArnLike)
    ])
    error_message = "every execution role trusts ECS for this account only, with no source ARN"
  }
}

run "a_postgres_url_in_the_environment_grants_db_access" {
  command = plan

  variables {
    models = null
    services = {
      app = {
        command         = ["x"], environment = { DB = "postgresql://u@db:5432/x" }, secrets = {}, image = "platform",
        port            = null, health_path = null, route = null, sso = false, s3_artifacts = false, s3_ingest = false,
        master_password = null, stop_timeout = null, minimum_healthy_percent = null, maximum_percent = null,
        replicas        = 1, cpu = 256, memory = 512
      }
      quiet = {
        command         = ["x"], environment = {}, secrets = {}, image = "platform",
        port            = null, health_path = null, route = null, sso = false, s3_artifacts = false, s3_ingest = false,
        master_password = null, stop_timeout = null, minimum_healthy_percent = null, maximum_percent = null,
        replicas        = 1, cpu = 256, memory = 512
      }
    }
  }

  assert {
    condition     = local.db_units == toset(["app"])
    error_message = "a unit with a postgres URL in its environment reaches Postgres; one without does not"
  }
}

run "platform_containers_drop_all_capabilities" {
  command = apply

  assert {
    condition = alltrue([
      for k, td in aws_ecs_task_definition.unit :
      local.units[k].image != "platform" || jsondecode(td.container_definitions)[0].linuxParameters.capabilities.drop == ["ALL"]
    ])
    error_message = "platform units drop every Linux capability"
  }
}

run "routes_match_the_rehearsal" {
  command = apply

  assert {
    condition     = one(one(aws_lb_listener_rule.route["serve"].condition).path_pattern).values == toset(["/v1/online/*"])
    error_message = "serve answers /v1/online/*"
  }
  assert {
    condition     = one(one(aws_lb_listener_rule.route["api"].condition).path_pattern).values == toset(["/v1/*", "/healthz"])
    error_message = "api answers /v1/* and its health check"
  }
  assert {
    condition     = length(setintersection(one(one(aws_lb_listener_rule.route["api"].condition).path_pattern).values, toset(["/docs", "/redoc", "/openapi.json"]))) == 0
    error_message = "the interactive API docs are not public"
  }
  assert {
    condition     = one([for c in aws_lb_listener_rule.route["mlflow"].condition : one(c.path_pattern).values if length(c.path_pattern) > 0]) == toset(["/mlflow", "/mlflow/*"])
    error_message = "mlflow answers under /mlflow"
  }
  assert {
    condition     = aws_lb_listener_rule.route["serve"].priority < aws_lb_listener_rule.route["api"].priority
    error_message = "the more specific serve rule wins over /v1/*"
  }
  assert {
    condition     = aws_lb_listener_rule.route["console"].priority > aws_lb_listener_rule.route["mlflow"].priority && aws_lb_listener_rule.route["mlflow"].priority > aws_lb_listener_rule.route["api"].priority
    error_message = "the catch-all console rule is last"
  }
  assert {
    condition     = alltrue([for k, u in local.routed_services : one(aws_ecs_service.unit[k].load_balancer).container_name == k && one(aws_ecs_service.unit[k].load_balancer).container_port == u.port])
    error_message = "each routed service registers its own container and port"
  }
  assert {
    condition     = alltrue([for k, tg in aws_lb_target_group.unit : tg.target_type == "ip" && tg.port == var.services[k].port && one(tg.health_check).path == var.services[k].health_path && tg.deregistration_delay == "30"])
    error_message = "target groups use the service port and health path"
  }
}

run "people_sign_in_machines_use_keys" {
  command = apply

  assert {
    condition     = alltrue([for k in ["console", "mlflow"] : aws_lb_listener_rule.route[k].action[0].type == "authenticate-cognito" && aws_lb_listener_rule.route[k].action[1].type == "forward"])
    error_message = "console and MLflow need a Cognito sign-in before the forward"
  }
  assert {
    condition     = alltrue([for k in ["api", "serve"] : length(aws_lb_listener_rule.route[k].action) == 1 && aws_lb_listener_rule.route[k].action[0].type == "forward"])
    error_message = "api and serve keep API keys and no SSO"
  }
  assert {
    condition     = aws_lb.main.drop_invalid_header_fields && aws_lb_listener.https.ssl_policy == "ELBSecurityPolicy-TLS13-1-2-2021-06" && aws_lb_listener.https.port == 443
    error_message = "TLS 1.2+ and no invalid headers"
  }
  assert {
    condition     = one(aws_lb_listener.http.default_action).type == "redirect" && one(one(aws_lb_listener.http.default_action).redirect).status_code == "HTTP_301"
    error_message = "plain HTTP redirects to HTTPS"
  }
  assert {
    condition     = one(aws_lb_listener.https.default_action).type == "fixed-response"
    error_message = "unknown paths get the fixed 404, never a service"
  }
  assert {
    condition     = one(aws_cognito_user_pool.main.admin_create_user_config).allow_admin_create_user_only
    error_message = "no self sign-up"
  }
  assert {
    condition     = aws_cognito_user_pool.main.deletion_protection == "ACTIVE" && one(aws_cognito_user_pool.main.password_policy).minimum_length >= 12
    error_message = "the user pool is protected and wants 12+ character passwords"
  }
  assert {
    condition     = aws_cognito_user_pool_client.alb.allowed_oauth_flows_user_pool_client && aws_cognito_user_pool_client.alb.allowed_oauth_flows == toset(["code"]) && aws_cognito_user_pool_client.alb.generate_secret
    error_message = "the ALB client may use the code flow (without the flag Cognito refuses the authorize call)"
  }
  assert {
    condition     = aws_cognito_user_pool_client.alb.callback_urls == toset(["https://${var.domain}/oauth2/idpresponse"])
    error_message = "the callback is the ALB's idpresponse on the domain"
  }
  assert {
    condition     = toset(keys(aws_cognito_user_group.role)) == toset(["peyto-viewer", "peyto-approver", "peyto-admin"])
    error_message = "one Cognito group per console role"
  }
}

run "mlflow_is_limited_by_source_address_and_mfa_stays_optional" {
  command = apply

  assert {
    condition     = one([for c in aws_lb_listener_rule.route["mlflow"].condition : c.source_ip if length(c.source_ip) > 0])[0].values == toset(["192.0.2.1/32"])
    error_message = "by default no real client matches the MLflow rule"
  }
  assert {
    condition     = alltrue([for k in ["console", "api", "serve"] : alltrue([for c in aws_lb_listener_rule.route[k].condition : length(c.source_ip) == 0])])
    error_message = "only the MLflow rule has a source address condition"
  }
  assert {
    condition     = aws_cognito_user_pool.main.mfa_configuration == "OPTIONAL"
    error_message = "MFA stays OPTIONAL by default (Cognito cannot switch an existing pool to ON)"
  }
}

run "mlflow_allowed_cidrs_replace_the_placeholder" {
  command = apply
  variables {
    mlflow_allowed_cidrs = ["203.0.113.0/24"]
    cognito_mfa          = "ON"
  }

  assert {
    condition     = one([for c in aws_lb_listener_rule.route["mlflow"].condition : c.source_ip if length(c.source_ip) > 0])[0].values == toset(["203.0.113.0/24"])
    error_message = "the allowed networks reach MLflow"
  }
  assert {
    condition     = aws_cognito_user_pool.main.mfa_configuration == "ON"
    error_message = "MFA is configurable"
  }
}

run "mlflow_cidrs_refuse_the_whole_internet" {
  command = plan
  variables {
    mlflow_allowed_cidrs = ["0.0.0.0/0"]
  }
  expect_failures = [var.mlflow_allowed_cidrs]
}

run "mlflow_cidrs_are_limited_in_number_size_and_family" {
  command = plan
  variables {
    mlflow_allowed_cidrs = ["10.0.0.0/16", "10.1.0.0/16", "10.2.0.0/16", "10.3.0.0/16"]
  }
  expect_failures = [var.mlflow_allowed_cidrs]
}

run "mlflow_cidrs_refuse_wide_ipv4_and_any_ipv6" {
  command = plan
  variables {
    mlflow_allowed_cidrs = ["8.0.0.0/7"]
  }
  expect_failures = [var.mlflow_allowed_cidrs]
}

run "mlflow_cidrs_refuse_ipv6" {
  command = plan
  variables {
    mlflow_allowed_cidrs = ["::/0"]
  }
  expect_failures = [var.mlflow_allowed_cidrs]
}

run "the_console_gets_the_alb_and_the_user_pool" {
  command = apply

  assert {
    condition     = contains([for e in jsondecode(aws_ecs_task_definition.unit["console"].container_definitions)[0].environment : "${e.name}=${e.value}"], "PEYTO_CONSOLE_ALB_ARN=${aws_lb.main.arn}")
    error_message = "the console verifies the ALB-signed identity against this ALB"
  }
  assert {
    condition     = contains([for e in jsondecode(aws_ecs_task_definition.unit["console"].container_definitions)[0].environment : "${e.name}=${e.value}"], "PEYTO_CONSOLE_COGNITO_ISSUER=https://cognito-idp.${var.region}.amazonaws.com/${aws_cognito_user_pool.main.id}")
    error_message = "the access token issuer is the user pool"
  }
  assert {
    condition     = contains([for e in jsondecode(aws_ecs_task_definition.unit["console"].container_definitions)[0].environment : "${e.name}=${e.value}"], "PEYTO_CONSOLE_COGNITO_CLIENT_ID=${aws_cognito_user_pool_client.alb.id}")
    error_message = "the access token client is the ALB client"
  }
  assert {
    condition     = !contains([for e in jsondecode(aws_ecs_task_definition.unit["console"].container_definitions)[0].environment : e.name], "PEYTO_CONSOLE_DEFAULT_ROLE")
    error_message = "still no default role"
  }
  assert {
    condition = alltrue([for k, td in aws_ecs_task_definition.unit : alltrue(concat(
      [for e in jsondecode(td.container_definitions)[0].environment : !can(regex("\\{[a-z_]+\\}", e.value))],
      [for c in jsondecode(td.container_definitions)[0].command : !can(regex("\\{[a-z_]+\\}", c))],
    ))])
    error_message = "no {placeholder} is left unsubstituted in any unit"
  }
}

run "dns_is_the_users_when_manage_dns_is_off" {
  command = apply

  assert {
    condition     = length(aws_route53_zone.main) == 0 && length(aws_acm_certificate.main) == 0 && length(aws_route53_record.alb) == 0 && length(aws_route53_record.cert_validation) == 0
    error_message = "manage_dns = false creates no Route 53 or ACM resource"
  }
  assert {
    condition     = aws_lb_listener.https.certificate_arn == var.certificate_arn
    error_message = "the listener uses the certificate the user supplied"
  }
}

run "manage_dns_creates_the_zone_certificate_and_alias" {
  command = apply
  variables {
    manage_dns      = true
    certificate_arn = null
  }

  assert {
    condition     = aws_route53_zone.main[0].name == var.domain && aws_acm_certificate.main[0].domain_name == var.domain && aws_acm_certificate.main[0].validation_method == "DNS"
    error_message = "a zone and a DNS-validated certificate for the domain"
  }
  assert {
    condition     = aws_route53_record.alb[0].name == var.domain && aws_route53_record.alb[0].type == "A" && one(aws_route53_record.alb[0].alias).name == aws_lb.main.dns_name
    error_message = "the domain is an alias to the ALB"
  }
  assert {
    condition     = aws_route53_record.cert_validation[0].zone_id == aws_route53_zone.main[0].zone_id
    error_message = "the certificate is validated in the zone"
  }
  assert {
    condition     = aws_lb_listener.https.certificate_arn == aws_acm_certificate_validation.main[0].certificate_arn
    error_message = "the listener waits for the validated certificate"
  }
  assert {
    condition     = aws_acm_certificate_validation.main[0].certificate_arn == aws_acm_certificate.main[0].arn
    error_message = "the validation is for the requested certificate"
  }
}

run "without_manage_dns_a_certificate_is_required" {
  command = plan
  variables {
    certificate_arn = null
  }
  expect_failures = [var.certificate_arn]
}

# The longest allowed name (20 characters) against each AWS length limit that a name feeds.
run "generated_names_fit_their_aws_limits_with_the_longest_name" {
  command = apply
  variables {
    name = "a2345678901234567890"
  }

  assert {
    condition     = alltrue([for r in concat(values(aws_iam_role.execution), values(aws_iam_role.task)) : length(r.name_prefix) <= 38])
    error_message = "an IAM role name_prefix is at most 38 characters"
  }
  assert {
    condition     = length(toset([for r in concat(values(aws_iam_role.execution), values(aws_iam_role.task)) : r.name_prefix])) == length(local.units) * 2
    error_message = "every unit keeps its own execution and task role prefix"
  }
  assert {
    condition     = alltrue([for tg in values(aws_lb_target_group.unit) : length(tg.name_prefix) <= 6])
    error_message = "a target group name_prefix is at most 6 characters"
  }
  assert {
    condition     = length(aws_lb.main.name) <= 32
    error_message = "the load balancer name is at most 32 characters"
  }
  assert {
    condition     = length(aws_s3_bucket.artifacts.bucket_prefix) <= 37
    error_message = "a bucket name_prefix is at most 37 characters"
  }
  assert {
    condition     = length(aws_cognito_user_pool_domain.main.domain) <= 63
    error_message = "a Cognito domain prefix is at most 63 characters"
  }
  assert {
    condition     = length(aws_db_instance.app.identifier) <= 63 && length(aws_db_instance.features.identifier) <= 63
    error_message = "an RDS identifier is at most 63 characters"
  }
  assert {
    condition     = alltrue([for g in concat([aws_security_group.alb, aws_security_group.one_shots, aws_security_group.db], values(aws_security_group.unit)) : length(g.name_prefix) <= 100])
    error_message = "a security group name_prefix fits its limit"
  }
}

run "final_snapshots_get_their_own_unique_names" {
  command = apply

  assert {
    condition     = aws_db_instance.app.final_snapshot_identifier == "${aws_db_instance.app.identifier}-final-${random_id.final_snapshot["app"].hex}"
    error_message = "the app final snapshot is named after the instance and a generated suffix"
  }
  assert {
    condition     = aws_db_instance.features.final_snapshot_identifier == "${aws_db_instance.features.identifier}-final-${random_id.final_snapshot["features"].hex}"
    error_message = "the features final snapshot is named after the instance and a generated suffix"
  }
  assert {
    condition     = aws_db_instance.app.final_snapshot_identifier != aws_db_instance.features.final_snapshot_identifier
    error_message = "the two instances never share a snapshot name"
  }
  assert {
    condition     = random_id.final_snapshot["app"].keepers["identifier"] == aws_db_instance.app.identifier && random_id.final_snapshot["app"].keepers["db_name"] == "forecast_app"
    error_message = "the suffix changes when the instance is replaced (identifier or database name)"
  }
}

run "without_protection_no_final_snapshot_is_named" {
  command = apply
  variables {
    deletion_protection = false
  }

  assert {
    condition     = aws_db_instance.app.final_snapshot_identifier == null && aws_db_instance.app.skip_final_snapshot && aws_db_instance.features.skip_final_snapshot
    error_message = "an unprotected deployment skips the final snapshot"
  }
}
