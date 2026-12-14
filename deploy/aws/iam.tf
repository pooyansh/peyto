# Per-unit roles. The execution role (used by ECS to start the task) may read exactly the
# secrets of its unit. The task role (used by the code) has no permission, except S3 where a
# unit asks for it.

locals {
  units = merge(var.services, var.one_shots)
  units_with_secrets = {
    for k, u in local.units : k => u if length(u.secrets) > 0 || u.master_password != null
  }
  # IAM allows a name_prefix of 38 characters at most. 26 characters of "<name>-<unit>", a hash of
  # the unit (so truncated names stay distinct) and a 3-character kind fit in 34.
  iam_prefix = {
    for k, u in local.units : k => "${substr("${var.name}-${k}", 0, 26)}-${substr(sha1(k), 0, 4)}"
  }
  # jsonencode, not a data source: a mocked data source returns no valid JSON.
  # Confused-deputy guard on both documents. The execution role is assumed by the ECS agent when
  # it starts a task, the task role by the task itself; only the task role also names the ARN
  # (the agent's source ARN is not one that is verified here, so the execution roles keep the
  # account condition alone). Both conditions need the live verification of docs/deploy-aws.md.
  ecs_tasks_trust_execution = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      Condition = {
        StringEquals = { "aws:SourceAccount" = data.aws_caller_identity.current.account_id }
      }
    }]
  })
  ecs_tasks_trust_task = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      Condition = {
        StringEquals = { "aws:SourceAccount" = data.aws_caller_identity.current.account_id }
        ArnLike      = { "aws:SourceArn" = "arn:aws:ecs:${var.region}:${data.aws_caller_identity.current.account_id}:*" }
      }
    }]
  })
}

resource "aws_iam_role" "execution" {
  for_each           = local.units
  name_prefix        = "${local.iam_prefix[each.key]}-x-"
  assume_role_policy = local.ecs_tasks_trust_execution
}

resource "aws_iam_role_policy_attachment" "execution" {
  for_each   = local.units
  role       = aws_iam_role.execution[each.key].name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

resource "aws_iam_role_policy" "secrets" {
  for_each = local.units_with_secrets
  name     = "secrets"
  role     = aws_iam_role.execution[each.key].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = "secretsmanager:GetSecretValue"
      Resource = concat(
        [for s in values(each.value.secrets) : aws_secretsmanager_secret.this[s].arn],
        each.value.master_password == null ? [] : [local.master_secret_arn[each.value.master_password]],
      )
    }]
  })
}

resource "aws_iam_role" "task" {
  for_each           = local.units
  name_prefix        = "${local.iam_prefix[each.key]}-t-"
  assume_role_policy = local.ecs_tasks_trust_task
}

resource "aws_iam_role_policy" "artifacts" {
  for_each = { for k, u in local.units : k => u if u.s3_artifacts }
  name     = "artifacts"
  role     = aws_iam_role.task[each.key].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:ListBucket"]
      Resource = [aws_s3_bucket.artifacts.arn, "${aws_s3_bucket.artifacts.arn}/*"]
    }]
  })
}

resource "aws_iam_role_policy" "ingest" {
  for_each = { for k, u in local.units : k => u if u.s3_ingest }
  name     = "ingest"
  role     = aws_iam_role.task[each.key].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = "s3:GetObject"
        Resource = "${aws_s3_bucket.artifacts.arn}/ingest/*"
      },
      {
        Effect    = "Allow"
        Action    = "s3:ListBucket"
        Resource  = aws_s3_bucket.artifacts.arn
        Condition = { StringLike = { "s3:prefix" = "ingest/*" } }
      },
    ]
  })
}

output "unit_secret_names" {
  description = "The Secrets Manager names each unit may read."
  value       = { for k, u in local.units : k => values(u.secrets) }
}
