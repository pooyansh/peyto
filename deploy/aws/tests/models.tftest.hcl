# Model containers (I-23): the isolated models subnets, the EFS run directories and the scoped
# RunTask rights of the workers. Offline, with a mocked AWS provider. Run with the rendered
# variables (models off by default; each run below turns it on):
#   scripts/tofu -chdir=deploy/aws test -var-file=../../tests/unit/deploy/golden/aws/terraform.tfvars.json

mock_provider "random" {}

mock_provider "aws" {
  mock_data "aws_availability_zones" {
    defaults = { names = ["ca-central-1a", "ca-central-1b", "ca-central-1d"] }
  }
  mock_data "aws_caller_identity" {
    defaults = { account_id = "123456789012" }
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
    defaults = {
      repository_url = "123456789012.dkr.ecr.ca-central-1.amazonaws.com/peyto"
      arn            = "arn:aws:ecr:ca-central-1:123456789012:repository/peyto"
    }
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
  mock_resource "aws_efs_file_system" {
    defaults = {
      id  = "fs-0123456789abcdef0"
      arn = "arn:aws:elasticfilesystem:ca-central-1:123456789012:file-system/fs-0123456789abcdef0"
    }
  }
  mock_resource "aws_efs_access_point" {
    defaults = { id = "fsap-0123456789abcdef0" }
  }
  mock_resource "aws_vpc_endpoint" {
    defaults = { prefix_list_id = "pl-0123456789abcdef0" }
  }
}

# The mock gives every resource of a kind the same id: tell the ones the tests compare apart.
override_resource {
  target = aws_iam_role.model_execution[0]
  values = { id = "model-execution", arn = "arn:aws:iam::123456789012:role/model-execution" }
}
override_resource {
  target = aws_security_group.models[0]
  values = { id = "sg-models" }
}
override_resource {
  target = aws_security_group.efs[0]
  values = { id = "sg-efs" }
}
override_resource {
  target = aws_security_group.endpoints[0]
  values = { id = "sg-endpoints" }
}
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
override_resource {
  target = aws_security_group.db
  values = { id = "sg-db" }
}
override_resource {
  target = aws_route_table.models[0]
  values = { id = "rtb-models" }
}

variables {
  models = {
    network      = "endpoints"
    worker_units = ["worker-exp", "worker-inf"]
    repository   = null
  }
}

run "models_off_creates_nothing_and_placeholders_empty" {
  command = apply
  variables {
    models = null
  }

  assert {
    condition     = length(aws_subnet.models) == 0 && length(aws_efs_file_system.runs) == 0 && length(aws_ecr_repository.models) == 0
    error_message = "without models nothing of the model network, the file system or the repository exists"
  }
  assert {
    condition     = length(aws_security_group.models) == 0 && length(aws_iam_role.model_execution) == 0 && length(aws_iam_role_policy.worker_models) == 0
    error_message = "without models there is no models security group, execution role or worker policy"
  }
  assert {
    condition     = local.placeholders.models_subnets == "" && local.placeholders.models_sg == "" && local.placeholders.model_execution_role == "" && local.placeholders.runs_efs == "" && local.placeholders.models_log_group == ""
    error_message = "the model placeholders are empty"
  }
  assert {
    condition     = alltrue([for k, td in aws_ecs_task_definition.unit : length(td.volume) == 0 && !strcontains(td.container_definitions, "mountPoints")])
    error_message = "no unit mounts the runs volume"
  }
}

run "model_execution_role_has_no_inline_policy" {
  command = apply

  assert {
    condition     = length(aws_iam_role.model_execution) == 1 && aws_iam_role.model_execution[0].assume_role_policy == local.ecs_tasks_trust_execution
    error_message = "only ECS tasks assume the model execution role"
  }
  assert {
    condition     = aws_iam_role_policy_attachment.model_execution[0].policy_arn == "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
    error_message = "the execution role holds the standard execution policy"
  }
  assert {
    condition     = length([for k, p in aws_iam_role_policy.secrets : k if p.role == aws_iam_role.model_execution[0].id]) == 0 && length([for k, p in aws_iam_role_policy.worker_models : k if p.role == aws_iam_role.model_execution[0].id]) == 0
    error_message = "no inline policy is attached to the model execution role (no secrets)"
  }
}

run "worker_passrole_only_model_execution_with_condition" {
  command = apply

  assert {
    condition     = toset(keys(aws_iam_role_policy.worker_models)) == toset(["worker-exp", "worker-inf"])
    error_message = "one policy per worker unit"
  }
  assert {
    condition = alltrue([
      for k, p in aws_iam_role_policy.worker_models :
      length([for s in jsondecode(p.policy).Statement : s if contains(flatten([s.Action]), "iam:PassRole")]) == 1
      && one([for s in jsondecode(p.policy).Statement : s if contains(flatten([s.Action]), "iam:PassRole")]).Resource == aws_iam_role.model_execution[0].arn
      && one([for s in jsondecode(p.policy).Statement : s if contains(flatten([s.Action]), "iam:PassRole")]).Condition.StringEquals["iam:PassedToService"] == "ecs-tasks.amazonaws.com"
    ])
    error_message = "PassRole is for the model execution role only, to ecs-tasks only"
  }
  assert {
    condition     = alltrue([for k, p in aws_iam_role_policy.worker_models : p.role == aws_iam_role.task[k].id])
    error_message = "the policies sit on the task roles of the worker units"
  }
}

run "runtask_scoped_to_model_family_and_cluster" {
  command = apply

  assert {
    condition = alltrue([
      for k, p in aws_iam_role_policy.worker_models :
      one([for s in jsondecode(p.policy).Statement : s if contains(flatten([s.Action]), "ecs:RunTask")]).Resource == "arn:aws:ecs:${var.region}:123456789012:task-definition/${var.name}-model-*"
      && one([for s in jsondecode(p.policy).Statement : s if contains(flatten([s.Action]), "ecs:RunTask")]).Condition.ArnEquals["ecs:cluster"] == aws_ecs_cluster.main.arn
    ])
    error_message = "RunTask is limited to <name>-model-* task definitions in this cluster"
  }
  assert {
    condition = alltrue([
      for k, p in aws_iam_role_policy.worker_models :
      one([for s in jsondecode(p.policy).Statement : s if contains(flatten([s.Action]), "ecs:StopTask")]).Condition.ArnEquals["ecs:cluster"] == aws_ecs_cluster.main.arn
    ])
    error_message = "StopTask is limited to this cluster"
  }
  assert {
    condition = alltrue([
      for k, p in aws_iam_role_policy.worker_models :
      one([for s in jsondecode(p.policy).Statement : s if s.Sid == "CreateAccessPoints"]).Condition.StringEquals["aws:RequestTag/peyto:deployment"] == var.name
    ])
    error_message = "access points can only be created with this deployment's tag"
  }
}

run "no_deregister_task_definition" {
  command = apply

  assert {
    condition = alltrue([
      for k, p in aws_iam_role_policy.worker_models :
      !strcontains(p.policy, "DeregisterTaskDefinition") && !strcontains(p.policy, "ecs:*") && !strcontains(p.policy, "iam:*")
    ])
    error_message = "workers cannot deregister task definitions, and no wildcard action is granted"
  }
}

run "models_sg_no_ingress_no_5432" {
  command = apply

  assert {
    condition = length([
      for r in concat(
        values(aws_vpc_security_group_ingress_rule.efs), values(aws_vpc_security_group_ingress_rule.endpoints),
        values(aws_vpc_security_group_ingress_rule.unit_from_alb), values(aws_vpc_security_group_ingress_rule.unit_from_unit),
        values(aws_vpc_security_group_ingress_rule.db_from_unit), [aws_vpc_security_group_ingress_rule.db_from_one_shots],
      ) : r if r.security_group_id == aws_security_group.models[0].id
    ]) == 0
    error_message = "nothing may connect to a model task"
  }
  assert {
    condition     = alltrue([for k, r in aws_vpc_security_group_egress_rule.models : try(r.from_port, 0) != 5432 && try(r.to_port, 0) != 5432 && r.ip_protocol != "-1"])
    error_message = "a model task reaches no database and has no allow-all egress"
  }
  assert {
    condition     = aws_vpc_security_group_egress_rule.models["efs"].from_port == 2049 && aws_vpc_security_group_egress_rule.models["efs"].referenced_security_group_id == aws_security_group.efs[0].id
    error_message = "a model task mounts its run directory over NFS and nothing else on the VPC"
  }
  assert {
    condition     = length([for r in aws_vpc_security_group_egress_rule.models : r if r.referenced_security_group_id == aws_security_group.db.id]) == 0
    error_message = "no rule names the database group"
  }
}

run "endpoints_mode_no_default_route_and_s3_endpoint_on_models_rt_only" {
  command = apply

  assert {
    condition     = length(aws_route.models_nat) == 0
    error_message = "with endpoints the models route table has no default route"
  }
  assert {
    condition     = toset(aws_vpc_endpoint.models_s3[0].route_table_ids) == toset([aws_route_table.models[0].id])
    error_message = "the S3 gateway endpoint is attached to the models route table only"
  }
  assert {
    condition     = !contains(aws_vpc_endpoint.models_s3[0].route_table_ids, aws_route_table.private.id) && !contains(aws_vpc_endpoint.models_s3[0].route_table_ids, aws_route_table.data.id) && !contains(aws_vpc_endpoint.models_s3[0].route_table_ids, aws_route_table.public.id)
    error_message = "the services route tables have no S3 endpoint"
  }
  assert {
    condition     = jsondecode(aws_vpc_endpoint.models_s3[0].policy).Statement[0].Action == "s3:GetObject" && jsondecode(aws_vpc_endpoint.models_s3[0].policy).Statement[0].Resource == "arn:aws:s3:::prod-${var.region}-starport-layer-bucket/*"
    error_message = "the S3 endpoint policy allows the ECR layer bucket only"
  }
  assert {
    condition     = toset(keys(aws_vpc_endpoint.models_interface)) == toset(["ecr.api", "ecr.dkr", "logs"]) && alltrue([for k, e in aws_vpc_endpoint.models_interface : e.private_dns_enabled && e.vpc_endpoint_type == "Interface" && toset(e.subnet_ids) == toset(aws_subnet.models[*].id)])
    error_message = "ECR (api, dkr) and logs endpoints with private DNS live in the models subnets"
  }
  assert {
    condition     = length(aws_security_group.endpoints) == 1 && toset(keys(aws_vpc_security_group_ingress_rule.endpoints)) == toset(concat(["models", "one-shots"], [for k in keys(var.services) : "unit-${k}"])) && alltrue([for k, r in aws_vpc_security_group_ingress_rule.endpoints : r.from_port == 443])
    error_message = "the endpoint group admits HTTPS from the models, one-shot and service groups"
  }
  assert {
    condition     = aws_vpc_security_group_egress_rule.models["endpoints"].referenced_security_group_id == aws_security_group.endpoints[0].id && aws_vpc_security_group_egress_rule.models["s3"].prefix_list_id == aws_vpc_endpoint.models_s3[0].prefix_list_id && !contains(keys(aws_vpc_security_group_egress_rule.models), "internet")
    error_message = "models reach the endpoints and the S3 prefix list on 443, not the internet"
  }
}

run "nat_mode_routes_through_nat_and_allows_443_anywhere" {
  command = apply
  variables {
    models = {
      network      = "nat"
      worker_units = ["worker-exp", "worker-inf"]
      repository   = null
    }
  }

  assert {
    condition     = length(aws_route.models_nat) == 1 && aws_route.models_nat[0].destination_cidr_block == "0.0.0.0/0" && aws_route.models_nat[0].nat_gateway_id == aws_nat_gateway.main.id && aws_route.models_nat[0].route_table_id == aws_route_table.models[0].id
    error_message = "with nat the models route table leaves through the NAT gateway"
  }
  assert {
    condition     = aws_vpc_security_group_egress_rule.models["internet"].from_port == 443 && aws_vpc_security_group_egress_rule.models["internet"].cidr_ipv4 == "0.0.0.0/0" && strcontains(aws_vpc_security_group_egress_rule.models["internet"].description, "internet")
    error_message = "with nat, models may reach HTTPS anywhere, and the rule says so"
  }
  assert {
    condition     = length(aws_vpc_endpoint.models_interface) == 0 && length(aws_vpc_endpoint.models_s3) == 0 && length(aws_security_group.endpoints) == 0
    error_message = "nat mode makes no endpoints"
  }
  assert {
    condition     = alltrue([for k, r in aws_vpc_security_group_egress_rule.models : try(r.from_port, 0) != 5432])
    error_message = "still no route to Postgres"
  }
}

run "efs_policy_allows_via_mount_target_and_denies_insecure" {
  command = apply

  assert {
    condition = (
      length([for s in jsondecode(aws_efs_file_system_policy.runs[0].policy).Statement : s if s.Effect == "Allow" && s.Principal == "*" && toset(s.Action) == toset(["elasticfilesystem:ClientMount", "elasticfilesystem:ClientWrite"]) && s.Condition.Bool["elasticfilesystem:AccessedViaMountTarget"] == "true"]) == 1
    )
    error_message = "an explicit Allow of mount and write through a mount target (model tasks have no role)"
  }
  assert {
    condition = (
      length([for s in jsondecode(aws_efs_file_system_policy.runs[0].policy).Statement : s if s.Effect == "Deny" && s.Principal == "*" && s.Condition.Bool["aws:SecureTransport"] == "false"]) == 1
    )
    error_message = "plain NFS is denied"
  }
  assert {
    condition     = length(aws_efs_mount_target.runs) == var.azs && toset([for m in aws_efs_mount_target.runs : m.subnet_id]) == toset(aws_subnet.models[*].id)
    error_message = "one mount target per availability zone, in the models subnets"
  }
  assert {
    condition     = toset(keys(aws_vpc_security_group_ingress_rule.efs)) == toset(concat(["models"], [for u in var.models.worker_units : "unit-${u}"])) && alltrue([for k, r in aws_vpc_security_group_ingress_rule.efs : r.from_port == 2049 && r.to_port == 2049])
    error_message = "NFS is admitted from the model workers' groups and the models group only"
  }
}

run "efs_encrypted" {
  command = apply

  assert {
    condition     = aws_efs_file_system.runs[0].encrypted
    error_message = "the runs file system is encrypted at rest"
  }
  assert {
    condition     = one(aws_efs_file_system.runs[0].lifecycle_policy).transition_to_ia == "AFTER_7_DAYS"
    error_message = "cold run directories move to Infrequent Access after 7 days"
  }
  assert {
    condition     = aws_efs_access_point.worker[0].root_directory[0].path == "/runs" && aws_efs_access_point.worker[0].posix_user[0].uid == 10001
    error_message = "workers mount /runs through an access point as uid 10001"
  }
}

run "models_repo_immutable_with_lifecycle" {
  command = apply

  assert {
    condition     = aws_ecr_repository.models[0].name == "${var.name}/models" && aws_ecr_repository.models[0].image_tag_mutability == "IMMUTABLE" && aws_ecr_repository.models[0].image_scanning_configuration[0].scan_on_push
    error_message = "model images: <name>/models, immutable tags, scanned on push"
  }
  assert {
    condition     = jsondecode(aws_ecr_lifecycle_policy.models[0].policy).rules[0].selection.tagStatus == "untagged" && jsondecode(aws_ecr_lifecycle_policy.models[0].policy).rules[0].selection.countNumber == 14
    error_message = "untagged images expire after 14 days"
  }
  assert {
    condition     = aws_cloudwatch_log_group.models[0].name == "/peyto/${var.name}/models" && aws_cloudwatch_log_group.models[0].retention_in_days == 30
    error_message = "model tasks log to /peyto/<name>/models for 30 days"
  }
}

run "worker_units_mount_runs_volume" {
  command = apply

  assert {
    condition = alltrue([
      for k in ["worker-exp", "worker-inf"] :
      length(aws_ecs_task_definition.unit[k].volume) == 1
      && one(aws_ecs_task_definition.unit[k].volume).name == "runs"
      && one(one(aws_ecs_task_definition.unit[k].volume).efs_volume_configuration).transit_encryption == "ENABLED"
      && one(one(one(aws_ecs_task_definition.unit[k].volume).efs_volume_configuration).authorization_config).iam == "ENABLED"
      && one(one(one(aws_ecs_task_definition.unit[k].volume).efs_volume_configuration).authorization_config).access_point_id == aws_efs_access_point.worker[0].id
    ])
    error_message = "worker units mount the runs file system through the worker access point with IAM"
  }
  assert {
    condition     = alltrue([for k in ["worker-exp", "worker-inf"] : jsondecode(aws_ecs_task_definition.unit[k].container_definitions)[0].mountPoints[0].containerPath == "/var/lib/peyto/runs" && jsondecode(aws_ecs_task_definition.unit[k].container_definitions)[0].mountPoints[0].sourceVolume == "runs"])
    error_message = "the runs volume appears at /var/lib/peyto/runs"
  }
  assert {
    condition     = alltrue([for k, td in aws_ecs_task_definition.unit : length(td.volume) == 0 if !contains(["worker-exp", "worker-inf"], k)])
    error_message = "no other unit mounts the file system"
  }
  assert {
    condition     = toset(keys(aws_vpc_security_group_egress_rule.unit_to_efs)) == toset(var.models.worker_units) && alltrue([for k, r in aws_vpc_security_group_egress_rule.unit_to_efs : r.from_port == 2049 && r.referenced_security_group_id == aws_security_group.efs[0].id && r.security_group_id == aws_security_group.unit[k].id])
    error_message = "only the model workers' groups may open NFS to the file system group"
  }
}

run "placeholders_are_filled_when_models_are_on" {
  command = apply

  assert {
    condition     = local.placeholders.models_sg == aws_security_group.models[0].id && local.placeholders.model_execution_role == aws_iam_role.model_execution[0].arn && local.placeholders.runs_efs == aws_efs_file_system.runs[0].id && local.placeholders.models_log_group == "/peyto/${var.name}/models" && local.placeholders.cluster_name == aws_ecs_cluster.main.name
    error_message = "placeholders carry the model resources"
  }
  assert {
    condition     = length(split(",", local.placeholders.models_subnets)) == var.azs
    error_message = "one models subnet per availability zone, comma-separated"
  }
}

run "models_subnets_do_not_overlap" {
  command = apply

  assert {
    condition     = length(aws_subnet.models) == var.azs && alltrue([for s in aws_subnet.models : !s.map_public_ip_on_launch])
    error_message = "one private models subnet per availability zone"
  }
  assert {
    condition = length(distinct(concat(
      aws_subnet.public[*].cidr_block, aws_subnet.private[*].cidr_block,
      aws_subnet.data[*].cidr_block, aws_subnet.models[*].cidr_block,
    ))) == 4 * var.azs
    error_message = "no two subnets share a CIDR"
  }
  assert {
    condition     = length(aws_route_table_association.models) == var.azs && alltrue([for a in aws_route_table_association.models : a.route_table_id == aws_route_table.models[0].id])
    error_message = "every models subnet uses the models route table"
  }
}

run "models_network_must_be_endpoints_or_nat" {
  command = plan
  variables {
    models = {
      network      = "internet"
      worker_units = ["worker-exp"]
      repository   = null
    }
  }
  expect_failures = [var.models]
}

run "worker_units_must_be_services" {
  command = plan
  variables {
    models = {
      network      = "endpoints"
      worker_units = ["nope"]
      repository   = null
    }
  }
  expect_failures = [var.models]
}

run "listtasks_is_wildcard_resource_scoped_by_cluster_condition" {
  command = apply

  assert {
    condition = alltrue([
      for k, p in aws_iam_role_policy.worker_models :
      one([for s in jsondecode(p.policy).Statement : s if contains(flatten([s.Action]), "ecs:ListTasks")]).Resource == "*"
      && one([for s in jsondecode(p.policy).Statement : s if contains(flatten([s.Action]), "ecs:ListTasks")]).Condition.ArnEquals["ecs:cluster"] == aws_ecs_cluster.main.arn
    ])
    error_message = "ListTasks authorizes against container instances: Resource * with the ecs:cluster condition"
  }
}

run "stoptask_only_for_this_deployments_model_tasks" {
  command = apply

  assert {
    condition = alltrue([
      for k, p in aws_iam_role_policy.worker_models :
      one([for s in jsondecode(p.policy).Statement : s if contains(flatten([s.Action]), "ecs:StopTask")]).Condition.StringEquals["aws:ResourceTag/peyto:deployment"] == var.name
      && one([for s in jsondecode(p.policy).Statement : s if contains(flatten([s.Action]), "ecs:StopTask")]).Condition.Null["aws:ResourceTag/peyto:run_key"] == "false"
      && one([for s in jsondecode(p.policy).Statement : s if contains(flatten([s.Action]), "ecs:StopTask")]).Condition.ArnEquals["ecs:cluster"] == aws_ecs_cluster.main.arn
    ])
    error_message = "StopTask needs this deployment's tag and a run_key tag on the task, so the api and other services cannot be stopped"
  }
  assert {
    condition = alltrue([
      for k, p in aws_iam_role_policy.worker_models :
      !contains(flatten([for s in jsondecode(p.policy).Statement : s.Action if s.Sid != "StopOwnModelTasks"]), "ecs:StopTask")
    ])
    error_message = "StopTask appears only in the tagged statement"
  }
}

run "register_task_definition_requires_the_deployment_tag" {
  command = apply

  assert {
    condition = alltrue([
      for k, p in aws_iam_role_policy.worker_models :
      one([for s in jsondecode(p.policy).Statement : s if contains(flatten([s.Action]), "ecs:RegisterTaskDefinition")]).Condition.StringEquals["aws:RequestTag/peyto:deployment"] == var.name
    ])
    error_message = "a task definition can only be registered with this deployment's tag"
  }
  assert {
    condition = alltrue([
      for k, p in aws_iam_role_policy.worker_models :
      length([for s in jsondecode(p.policy).Statement : s if contains(flatten([s.Action]), "ecs:RegisterTaskDefinition") && contains(flatten([s.Action]), "ecs:DescribeTaskDefinition")]) == 0
    ])
    error_message = "the read-only describe is not tied to the register condition"
  }
}

run "access_point_tag_on_create_is_scoped_to_the_deployment_tag" {
  command = apply

  assert {
    condition = alltrue([
      for k, p in aws_iam_role_policy.worker_models :
      one([for s in jsondecode(p.policy).Statement : s if s.Sid == "CreateTaggedAccessPoints"]).Resource == "arn:aws:elasticfilesystem:${var.region}:123456789012:access-point/*"
      && toset(one([for s in jsondecode(p.policy).Statement : s if s.Sid == "CreateTaggedAccessPoints"]).Action) == toset(["elasticfilesystem:CreateAccessPoint", "elasticfilesystem:TagResource"])
      && one([for s in jsondecode(p.policy).Statement : s if s.Sid == "CreateTaggedAccessPoints"]).Condition.StringEquals["aws:RequestTag/peyto:deployment"] == var.name
    ])
    error_message = "CreateAccessPoint and TagResource on access points need this deployment's request tag"
  }
  assert {
    condition = alltrue([
      for k, p in aws_iam_role_policy.worker_models :
      !contains(flatten([for s in jsondecode(p.policy).Statement : s.Action if s.Sid == "UseTheRunsFileSystem"]), "elasticfilesystem:TagResource")
    ])
    error_message = "no unconditioned TagResource on the file system"
  }
}

run "interface_endpoint_policies_keep_traffic_in_this_account" {
  command = apply

  assert {
    condition = alltrue([
      for k, e in aws_vpc_endpoint.models_interface :
      jsondecode(e.policy).Statement[0].Effect == "Allow"
      && jsondecode(e.policy).Statement[0].Condition.StringEquals["aws:PrincipalAccount"] == "123456789012"
    ])
    error_message = "every interface endpoint admits principals of this account only"
  }
  assert {
    condition     = alltrue([for r in jsondecode(aws_vpc_endpoint.models_interface["logs"].policy).Statement[0].Resource : strcontains(r, "log-group:/peyto/${var.name}/")]) && toset(jsondecode(aws_vpc_endpoint.models_interface["logs"].policy).Statement[0].Action) == toset(["logs:CreateLogStream", "logs:PutLogEvents"])
    error_message = "the logs endpoint only lets log events into this deployment's log groups"
  }
}

run "model_execution_role_trust_is_scoped" {
  command = apply

  assert {
    condition     = jsondecode(aws_iam_role.model_execution[0].assume_role_policy).Statement[0].Condition.StringEquals["aws:SourceAccount"] == "123456789012" && !can(jsondecode(aws_iam_role.model_execution[0].assume_role_policy).Statement[0].Condition.ArnLike)
    error_message = "the model execution role trusts ECS for this account only (no source ARN)"
  }
}
