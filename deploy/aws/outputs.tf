output "vpc_id" {
  description = "The VPC."
  value       = aws_vpc.main.id
}

output "private_subnet_ids" {
  description = "Subnets of the Fargate tasks."
  value       = aws_subnet.private[*].id
}

output "services_security_group_id" {
  description = "Security group of the Fargate tasks."
  value       = aws_security_group.services.id
}
