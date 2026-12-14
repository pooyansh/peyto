output "vpc_id" {
  description = "The VPC."
  value       = aws_vpc.main.id
}

output "private_subnet_ids" {
  description = "Subnets of the Fargate tasks."
  value       = aws_subnet.private[*].id
}

output "service_security_group_ids" {
  description = "Security group of each service (one per service)."
  value       = { for k, g in aws_security_group.unit : k => g.id }
}

output "one_shots_security_group_id" {
  description = "Security group of the one-shot tasks."
  value       = aws_security_group.one_shots.id
}

output "app_db_address" {
  description = "Endpoint of the application database."
  value       = aws_db_instance.app.address
}

output "features_db_address" {
  description = "Endpoint of the feature store database."
  value       = aws_db_instance.features.address
}

output "artifacts_bucket" {
  description = "MLflow artifact bucket."
  value       = aws_s3_bucket.artifacts.bucket
}

output "ingest_uri" {
  description = "Where the load one-shot reads its input files."
  value       = "s3://${aws_s3_bucket.artifacts.bucket}/ingest/"
}

output "ecr_platform_url" {
  description = "Repository of the platform image."
  value       = aws_ecr_repository.platform.repository_url
}

output "ecr_mlflow_url" {
  description = "Repository of the MLflow image."
  value       = aws_ecr_repository.mlflow.repository_url
}

output "cluster_name" {
  description = "The ECS cluster."
  value       = aws_ecs_cluster.main.name
}

output "one_shot_task_definitions" {
  description = "Task definition family of each one-shot, for aws ecs run-task."
  value       = { for k in keys(var.one_shots) : k => aws_ecs_task_definition.unit[k].family }
}

output "run_task_network" {
  description = "Value of --network-configuration for aws ecs run-task."
  value = jsonencode({
    awsvpcConfiguration = {
      subnets        = aws_subnet.private[*].id
      securityGroups = [aws_security_group.one_shots.id]
      assignPublicIp = "DISABLED"
    }
  })
}

output "alb_dns_name" {
  description = "Point a CNAME of the domain here (unless manage_dns)."
  value       = aws_lb.main.dns_name
}

output "cognito_user_pool_id" {
  description = "Create users here (aws cognito-idp admin-create-user)."
  value       = aws_cognito_user_pool.main.id
}

output "login_domain" {
  description = "Hosted sign-in domain of the user pool."
  value       = "${aws_cognito_user_pool_domain.main.domain}.auth.${var.region}.amazoncognito.com"
}

output "dns_name_servers" {
  description = "With manage_dns, delegate the domain to these name servers."
  value       = one(aws_route53_zone.main[*].name_servers)
}

output "models_subnet_ids" {
  description = "Subnets of the model tasks (empty when models are off)."
  value       = aws_subnet.models[*].id
}

output "models_security_group_id" {
  description = "Security group of the model tasks."
  value       = one(aws_security_group.models[*].id)
}

output "model_execution_role_arn" {
  description = "Execution role of the model tasks."
  value       = one(aws_iam_role.model_execution[*].arn)
}

output "runs_efs_id" {
  description = "File system that holds the run directories."
  value       = one(aws_efs_file_system.runs[*].id)
}

output "ecr_models_url" {
  description = "Repository of the model images (peyto-model image build pushes here)."
  value       = one(aws_ecr_repository.models[*].repository_url)
}
