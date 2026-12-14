# One task definition per unit, one ECS service per entry of var.services. One-shots are task
# definitions only: run them with `aws ecs run-task` (docs/deploy-aws.md).

locals {
  # The MLflow image has a linux/arm64 manifest (checked with docker buildx imagetools
  # inspect ghcr.io/mlflow/mlflow:v3.18.0), so every unit runs on ARM64.
  cpu_architecture = { platform = "ARM64", mlflow = "ARM64" }

  # Values known only after apply, substituted into {name} placeholders of the rendered
  # environment and commands. Unknown names stay as they are.
  placeholders = {
    app_db_host       = aws_db_instance.app.address
    features_db_host  = aws_db_instance.features.address
    artifacts_bucket  = aws_s3_bucket.artifacts.bucket
    alb_arn           = aws_lb.main.arn
    cognito_issuer    = local.cognito_issuer
    cognito_client_id = aws_cognito_user_pool_client.alb.id
    cluster_name      = aws_ecs_cluster.main.name
    # Empty while var.models is null.
    models_subnets       = join(",", aws_subnet.models[*].id)
    models_sg            = join("", aws_security_group.models[*].id)
    model_execution_role = join("", aws_iam_role.model_execution[*].arn)
    runs_efs             = join("", aws_efs_file_system.runs[*].id)
    models_log_group     = join("", aws_cloudwatch_log_group.models[*].name)
  }

  resolved = {
    for k, u in local.units : k => {
      command = [
        for c in u.command : join("", [
          for t in regexall("\\{[a-z_]+\\}|[^{]+|\\{", c) :
          startswith(t, "{") && endswith(t, "}") ? lookup(local.placeholders, trim(t, "{}"), t) : t
        ])
      ]
      environment = {
        for n, v in u.environment : n => join("", [
          for t in regexall("\\{[a-z_]+\\}|[^{]+|\\{", v) :
          startswith(t, "{") && endswith(t, "}") ? lookup(local.placeholders, trim(t, "{}"), t) : t
        ])
      }
    }
  }
}

resource "aws_ecs_cluster" "main" {
  name = var.name
  setting {
    name  = "containerInsights"
    value = "enabled"
  }
}

resource "aws_service_discovery_http_namespace" "main" {
  name = "${var.name}.internal"
}

resource "aws_ecs_task_definition" "unit" {
  for_each                 = local.units
  family                   = "${var.name}-${each.key}"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = tostring(each.value.cpu)
  memory                   = tostring(each.value.memory)
  execution_role_arn       = aws_iam_role.execution[each.key].arn
  task_role_arn            = aws_iam_role.task[each.key].arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = local.cpu_architecture[each.value.image]
  }

  container_definitions = jsonencode([merge(
    {
      name      = each.key
      image     = local.image[each.value.image]
      essential = true
      command   = local.resolved[each.key].command
      environment = [
        for n, v in local.resolved[each.key].environment : { name = n, value = v }
      ]
      secrets = concat(
        [for n, s in each.value.secrets : { name = n, valueFrom = aws_secretsmanager_secret.this[s].arn }],
        # The RDS-managed admin secret is JSON; ":password::" picks the key and follows rotation.
        each.value.master_password == null ? [] : [{
          name      = "PGPASSWORD"
          valueFrom = "${local.master_secret_arn[each.value.master_password]}:password::"
        }],
      )
      portMappings = each.value.port == null ? [] : [{
        name          = each.key
        containerPort = each.value.port
        protocol      = "tcp"
        appProtocol   = "http"
      }]
      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.unit[each.key].name
          "awslogs-region"        = var.region
          "awslogs-stream-prefix" = each.key
        }
      }
    },
    each.value.stop_timeout == null ? {} : { stopTimeout = each.value.stop_timeout },
    # The platform image needs no Linux capability. The upstream MLflow image is left as it is.
    each.value.image == "platform" ? { linuxParameters = { capabilities = { drop = ["ALL"] } } } : {},
    contains(local.model_workers, each.key) ? {
      mountPoints = [{ sourceVolume = "runs", containerPath = local.runs_mount_path, readOnly = false }]
    } : {},
  )])

  # Workers that start model tasks read and write the run directories.
  dynamic "volume" {
    for_each = contains(local.model_workers, each.key) ? [1] : []
    content {
      name = "runs"
      efs_volume_configuration {
        file_system_id     = aws_efs_file_system.runs[0].id
        transit_encryption = "ENABLED"
        authorization_config {
          access_point_id = aws_efs_access_point.worker[0].id
          iam             = "ENABLED"
        }
      }
    }
  }
}

resource "aws_ecs_service" "unit" {
  for_each        = var.services
  name            = each.key
  cluster         = aws_ecs_cluster.main.id
  task_definition = aws_ecs_task_definition.unit[each.key].arn
  desired_count   = var.start_services ? each.value.replicas : 0
  launch_type     = "FARGATE"

  deployment_minimum_healthy_percent = coalesce(each.value.minimum_healthy_percent, var.rollout.minimum_healthy_percent)
  deployment_maximum_percent         = coalesce(each.value.maximum_percent, var.rollout.maximum_percent)
  enable_execute_command             = false
  # A new task has this long before the ALB health check counts against it.
  health_check_grace_period_seconds = each.value.route == null ? null : var.rollout.health_check_grace_period_seconds

  network_configuration {
    subnets          = aws_subnet.private[*].id
    security_groups  = [aws_security_group.unit[each.key].id]
    assign_public_ip = false
  }

  service_connect_configuration {
    enabled   = true
    namespace = aws_service_discovery_http_namespace.main.arn
    dynamic "service" {
      for_each = each.value.port == null ? [] : [each.value.port]
      content {
        port_name = each.key
        client_alias {
          dns_name = each.key
          port     = service.value
        }
      }
    }
  }

  dynamic "load_balancer" {
    for_each = each.value.route == null ? [] : [each.value]
    content {
      target_group_arn = aws_lb_target_group.unit[each.key].arn
      container_name   = each.key
      container_port   = load_balancer.value.port
    }
  }

  # The target group must be attached to a listener before a service registers with it.
  depends_on = [aws_lb_listener_rule.route]

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }
}
