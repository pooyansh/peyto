# Model containers (I-23): workers start one Fargate task per model run. The tasks live in their
# own "models" subnets, hold no IAM role and no secret, and see only their image's run
# directories on EFS. Everything here is off (count 0) unless var.models is set.
#
# models.network picks how a model task reaches its image. endpoints: the models route table has
# no default route (the VPC resolver still answers DNS, a known exfiltration limit: see
# docs/deploy-aws.md), and ECR, CloudWatch Logs and S3 (the ECR layer bucket only) are reached
# through VPC endpoints. nat: the models route table leaves through the NAT gateway, and the
# task can reach the internet over HTTPS.

locals {
  models_on        = var.models != null
  models_endpoints = local.models_on && try(var.models.network, "") == "endpoints"
  models_nat       = local.models_on && try(var.models.network, "") == "nat"
  models_az_count  = local.models_on ? var.azs : 0
  model_workers    = local.models_on ? toset(var.models.worker_units) : toset([])
  models_repo_arn  = local.models_on ? coalesce(join("", aws_ecr_repository.models[*].arn), "arn:aws:ecr:${var.region}:${data.aws_caller_identity.current.account_id}:repository/${coalesce(var.models.repository, "unused")}") : ""
  efs_arn          = join("", aws_efs_file_system.runs[*].arn)
  # Mounted at this path in the worker units, and named by PEYTO_RUNS_DIR.
  runs_mount_path = "/var/lib/peyto/runs"
  # Task definition ARNs the workers register and run: <name>-model-<digest>.
  model_family_arn = "arn:aws:ecs:${var.region}:${data.aws_caller_identity.current.account_id}:task-definition/${var.name}-model-*"
  model_endpoints  = local.models_endpoints ? toset(["ecr.api", "ecr.dkr", "logs"]) : toset([])
}

# The fourth subnet tier (indexes 12 and up; public 0-2, private 4-6, data 8-10 are taken).
resource "aws_subnet" "models" {
  count                   = local.models_az_count
  vpc_id                  = aws_vpc.main.id
  availability_zone       = local.azs[count.index]
  cidr_block              = cidrsubnet(var.vpc_cidr, 4, 12 + count.index)
  map_public_ip_on_launch = false
  tags                    = { Name = "${var.name}-models-${local.azs[count.index]}" }
}

resource "aws_route_table" "models" {
  count  = local.models_on ? 1 : 0
  vpc_id = aws_vpc.main.id
  tags   = { Name = "${var.name}-models" }
}

resource "aws_route_table_association" "models" {
  count          = local.models_az_count
  subnet_id      = aws_subnet.models[count.index].id
  route_table_id = aws_route_table.models[0].id
}

# Only with network = "nat". With endpoints the table has no default route at all.
resource "aws_route" "models_nat" {
  count                  = local.models_nat ? 1 : 0
  route_table_id         = aws_route_table.models[0].id
  destination_cidr_block = "0.0.0.0/0"
  nat_gateway_id         = aws_nat_gateway.main.id
}

resource "aws_security_group" "models" {
  count       = local.models_on ? 1 : 0
  name_prefix = "${var.name}-models-"
  description = "Model tasks (no ingress)"
  vpc_id      = aws_vpc.main.id
  tags        = { Name = "${var.name}-models" }
  lifecycle { create_before_destroy = true }
}

resource "aws_security_group" "efs" {
  count       = local.models_on ? 1 : 0
  name_prefix = "${var.name}-efs-"
  description = "Run directories on EFS"
  vpc_id      = aws_vpc.main.id
  tags        = { Name = "${var.name}-efs" }
  lifecycle { create_before_destroy = true }
}

resource "aws_security_group" "endpoints" {
  count       = local.models_endpoints ? 1 : 0
  name_prefix = "${var.name}-endpoints-"
  description = "Interface endpoints of the models subnets"
  vpc_id      = aws_vpc.main.id
  tags        = { Name = "${var.name}-endpoints" }
  lifecycle { create_before_destroy = true }
}

# A model task has no ingress rule and no rule towards Postgres. Its egress is the file system,
# and either the endpoints and the S3 prefix list, or HTTPS anywhere (nat).
resource "aws_vpc_security_group_egress_rule" "models" {
  for_each = local.models_on ? merge(
    { efs = "nfs" },
    local.models_endpoints ? { endpoints = "endpoints", s3 = "s3" } : {},
    local.models_nat ? { internet = "internet" } : {},
  ) : {}
  security_group_id = aws_security_group.models[0].id
  ip_protocol       = "tcp"
  from_port         = each.key == "efs" ? 2049 : 443
  to_port           = each.key == "efs" ? 2049 : 443
  description = {
    efs       = "Model tasks mount their run directory"
    endpoints = "Model tasks reach the ECR and Logs endpoints"
    s3        = "Model tasks pull image layers through the S3 gateway endpoint"
    internet  = "Model tasks can reach the internet over HTTPS (models.network = nat)"
  }[each.key]
  referenced_security_group_id = each.key == "efs" ? aws_security_group.efs[0].id : (each.key == "endpoints" ? aws_security_group.endpoints[0].id : null)
  prefix_list_id               = each.key == "s3" ? aws_vpc_endpoint.models_s3[0].prefix_list_id : null
  cidr_ipv4                    = each.key == "internet" ? "0.0.0.0/0" : null
}

resource "aws_vpc_security_group_egress_rule" "unit_to_efs" {
  for_each                     = local.model_workers
  security_group_id            = aws_security_group.unit[each.key].id
  ip_protocol                  = "tcp"
  from_port                    = 2049
  to_port                      = 2049
  referenced_security_group_id = aws_security_group.efs[0].id
  description                  = "${each.key} mounts the run directories"
}

resource "aws_vpc_security_group_ingress_rule" "efs" {
  for_each = local.models_on ? merge(
    { for u in local.model_workers : "unit-${u}" => aws_security_group.unit[u].id },
    { models = aws_security_group.models[0].id },
  ) : {}
  security_group_id            = aws_security_group.efs[0].id
  ip_protocol                  = "tcp"
  from_port                    = 2049
  to_port                      = 2049
  referenced_security_group_id = each.value
  description                  = "NFS from the ${each.key} group"
}

# Private DNS makes ECR and Logs resolve to these endpoints for the whole VPC, so the services'
# own ECR and Logs traffic uses them too (hence the service groups below).
resource "aws_vpc_endpoint" "models_interface" {
  for_each            = local.model_endpoints
  vpc_id              = aws_vpc.main.id
  service_name        = "com.amazonaws.${var.region}.${each.key}"
  vpc_endpoint_type   = "Interface"
  subnet_ids          = aws_subnet.models[*].id
  security_group_ids  = [aws_security_group.endpoints[0].id]
  private_dns_enabled = true
  tags                = { Name = "${var.name}-${each.key}" }
  # Without a policy a model task could use the endpoint to reach another account's ECR or
  # log groups. ECR admits principals of this account; Logs also only takes log events for this
  # deployment's groups (the services' own awslogs traffic uses these endpoints too).
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [merge(
      {
        Sid       = "ThisAccountOnly"
        Effect    = "Allow"
        Principal = "*"
        Condition = { StringEquals = { "aws:PrincipalAccount" = data.aws_caller_identity.current.account_id } }
      },
      each.key == "logs" ? {
        Action = tolist(["logs:CreateLogStream", "logs:PutLogEvents"])
        Resource = tolist([
          "arn:aws:logs:${var.region}:${data.aws_caller_identity.current.account_id}:log-group:/peyto/${var.name}/*",
          "arn:aws:logs:${var.region}:${data.aws_caller_identity.current.account_id}:log-group:/peyto/${var.name}/*:*",
        ])
        } : {
        Action   = tolist(["*"])
        Resource = tolist(["*"])
      },
    )]
  })
}

resource "aws_vpc_security_group_ingress_rule" "endpoints" {
  for_each = local.models_endpoints ? merge(
    { models = aws_security_group.models[0].id, one-shots = aws_security_group.one_shots.id },
    { for k, g in aws_security_group.unit : "unit-${k}" => g.id },
  ) : {}
  security_group_id            = aws_security_group.endpoints[0].id
  ip_protocol                  = "tcp"
  from_port                    = 443
  to_port                      = 443
  referenced_security_group_id = each.value
  description                  = "HTTPS from the ${each.key} group"
}

# Attached to the models route table only: the services keep reaching S3 through the NAT.
resource "aws_vpc_endpoint" "models_s3" {
  count             = local.models_endpoints ? 1 : 0
  vpc_id            = aws_vpc.main.id
  service_name      = "com.amazonaws.${var.region}.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = [aws_route_table.models[0].id]
  tags              = { Name = "${var.name}-models-s3" }
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "EcrLayersOnly"
      Effect    = "Allow"
      Principal = "*"
      Action    = "s3:GetObject"
      Resource  = "arn:aws:s3:::prod-${var.region}-starport-layer-bucket/*"
    }]
  })
}

resource "aws_efs_file_system" "runs" {
  count     = local.models_on ? 1 : 0
  encrypted = true
  tags      = { Name = "${var.name}-runs" }
  lifecycle_policy {
    transition_to_ia = "AFTER_7_DAYS"
  }
}

# EFS allows one mount target per availability zone. Workers in the private subnets reach it
# over local VPC routing, admitted by the efs group.
resource "aws_efs_mount_target" "runs" {
  count           = local.models_az_count
  file_system_id  = aws_efs_file_system.runs[0].id
  subnet_id       = aws_subnet.models[count.index].id
  security_groups = [aws_security_group.efs[0].id]
}

# The workers' own mount: the /runs tree, as uid 10001. Each image's model tasks use an access
# point of their own below /runs/<digest>, made by the worker.
resource "aws_efs_access_point" "worker" {
  count          = local.models_on ? 1 : 0
  file_system_id = aws_efs_file_system.runs[0].id
  posix_user {
    uid = 10001
    gid = 10001
  }
  root_directory {
    path = "/runs"
    creation_info {
      owner_uid   = 10001
      owner_gid   = 10001
      permissions = "0750"
    }
  }
  tags = { Name = "${var.name}-worker" }
}

# Model tasks have no IAM role, so they are admitted by the explicit Allow (through a mount
# target) and plain NFS is denied.
resource "aws_efs_file_system_policy" "runs" {
  count          = local.models_on ? 1 : 0
  file_system_id = aws_efs_file_system.runs[0].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid       = "AllowThroughMountTarget"
        Effect    = "Allow"
        Principal = "*"
        Action    = ["elasticfilesystem:ClientMount", "elasticfilesystem:ClientWrite"]
        Resource  = aws_efs_file_system.runs[0].arn
        Condition = { Bool = { "elasticfilesystem:AccessedViaMountTarget" = "true" } }
      },
      {
        Sid       = "DenyInsecureTransport"
        Effect    = "Deny"
        Principal = "*"
        Action    = "*"
        Resource  = aws_efs_file_system.runs[0].arn
        Condition = { Bool = { "aws:SecureTransport" = "false" } }
      },
    ]
  })
}

resource "aws_ecr_repository" "models" {
  count                = local.models_on && var.models.repository == null ? 1 : 0
  name                 = "${var.name}/models"
  image_tag_mutability = "IMMUTABLE"
  force_delete         = !var.deletion_protection
  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "models" {
  count      = length(aws_ecr_repository.models)
  repository = aws_ecr_repository.models[0].name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Untagged images expire after 14 days"
      selection = {
        tagStatus   = "untagged"
        countType   = "sinceImagePushed"
        countUnit   = "days"
        countNumber = 14
      }
      action = { type = "expire" }
    }]
  })
}

resource "aws_cloudwatch_log_group" "models" {
  count             = local.models_on ? 1 : 0
  name              = "/peyto/${var.name}/models"
  retention_in_days = 30
}

# Pulls the image and writes logs, nothing else: no secrets, and no inline policy.
resource "aws_iam_role" "model_execution" {
  count              = local.models_on ? 1 : 0
  name_prefix        = "${substr(var.name, 0, 20)}-model-x-"
  assume_role_policy = local.ecs_tasks_trust_execution
}

resource "aws_iam_role_policy_attachment" "model_execution" {
  count      = local.models_on ? 1 : 0
  role       = aws_iam_role.model_execution[0].name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

# What a worker needs to start, watch and stop model tasks, and to give each image its task
# definition and access point. There is no DeregisterTaskDefinition. IAM cannot make RunTask use
# the models subnets and group (the caller chooses networkConfiguration); docs/deploy-aws.md.
resource "aws_iam_role_policy" "worker_models" {
  for_each = local.model_workers
  name     = "models"
  role     = aws_iam_role.task[each.key].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid       = "RunModelTasks"
        Effect    = "Allow"
        Action    = "ecs:RunTask"
        Resource  = local.model_family_arn
        Condition = { ArnEquals = { "ecs:cluster" = aws_ecs_cluster.main.arn } }
      },
      {
        Sid       = "WatchModelTasks"
        Effect    = "Allow"
        Action    = "ecs:DescribeTasks"
        Resource  = "*"
        Condition = { ArnEquals = { "ecs:cluster" = aws_ecs_cluster.main.arn } }
      },
      {
        # The tags are set by RunTask; the services of the cluster carry none of them, so a
        # worker cannot stop the api or another service.
        Sid      = "StopOwnModelTasks"
        Effect   = "Allow"
        Action   = "ecs:StopTask"
        Resource = "*"
        Condition = {
          ArnEquals    = { "ecs:cluster" = aws_ecs_cluster.main.arn }
          StringEquals = { "aws:ResourceTag/peyto:deployment" = var.name }
          Null         = { "aws:ResourceTag/peyto:run_key" = "false" }
        }
      },
      {
        # ListTasks authorizes against container instances, so it takes Resource * and the
        # cluster condition key.
        Sid       = "ListTasks"
        Effect    = "Allow"
        Action    = "ecs:ListTasks"
        Resource  = "*"
        Condition = { ArnEquals = { "ecs:cluster" = aws_ecs_cluster.main.arn } }
      },
      {
        # Read-only, and the API supports no resource scoping.
        Sid      = "DescribeTaskDefinitions"
        Effect   = "Allow"
        Action   = "ecs:DescribeTaskDefinition"
        Resource = "*"
      },
      {
        # AWS allows no resource scoping here; the tag condition ties it to this deployment.
        Sid       = "RegisterTaggedTaskDefinitions"
        Effect    = "Allow"
        Action    = "ecs:RegisterTaskDefinition"
        Resource  = "*"
        Condition = { StringEquals = { "aws:RequestTag/peyto:deployment" = var.name } }
      },
      {
        Sid       = "TagWhatItCreates"
        Effect    = "Allow"
        Action    = "ecs:TagResource"
        Resource  = "*"
        Condition = { StringEquals = { "ecs:CreateAction" = ["RunTask", "RegisterTaskDefinition"] } }
      },
      {
        Sid       = "PassTheExecutionRoleOnly"
        Effect    = "Allow"
        Action    = "iam:PassRole"
        Resource  = aws_iam_role.model_execution[0].arn
        Condition = { StringEquals = { "iam:PassedToService" = "ecs-tasks.amazonaws.com" } }
      },
      {
        Sid      = "CheckImages"
        Effect   = "Allow"
        Action   = "ecr:DescribeImages"
        Resource = local.models_repo_arn
      },
      {
        Sid       = "CreateAccessPoints"
        Effect    = "Allow"
        Action    = "elasticfilesystem:CreateAccessPoint"
        Resource  = local.efs_arn
        Condition = { StringEquals = { "aws:RequestTag/peyto:deployment" = var.name } }
      },
      {
        # Tags given at creation are authorized against the new access point.
        Sid       = "CreateTaggedAccessPoints"
        Effect    = "Allow"
        Action    = ["elasticfilesystem:CreateAccessPoint", "elasticfilesystem:TagResource"]
        Resource  = "arn:aws:elasticfilesystem:${var.region}:${data.aws_caller_identity.current.account_id}:access-point/*"
        Condition = { StringEquals = { "aws:RequestTag/peyto:deployment" = var.name } }
      },
      {
        Sid    = "UseTheRunsFileSystem"
        Effect = "Allow"
        Action = [
          "elasticfilesystem:DescribeAccessPoints",
          "elasticfilesystem:ClientMount",
          "elasticfilesystem:ClientWrite",
        ]
        Resource = local.efs_arn
      },
    ]
  })
}
