# Offline suite: a mocked AWS provider, so no account, no credentials and no network call.
# Run with the rendered variables:
#   scripts/tofu -chdir=deploy/aws test -var-file=../../tests/unit/deploy/golden/aws/terraform.tfvars.json

mock_provider "aws" {
  mock_data "aws_availability_zones" {
    defaults = { names = ["ca-central-1a", "ca-central-1b", "ca-central-1d"] }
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
