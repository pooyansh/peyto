# VPC with three subnet tiers. public: ALB and NAT. private: Fargate tasks (leave through the
# NAT). data: RDS, with no route out at all. One NAT gateway is the lean first cut.

data "aws_availability_zones" "available" {
  state = "available"
}

locals {
  azs = slice(data.aws_availability_zones.available.names, 0, var.azs)
  routed_services = {
    for k, u in var.services : k => u if u.route != null
  }

  # East-west rules come from the units themselves. A unit calls a service when its command or
  # environment names it by its Service Connect address (http://<service>:<port>), so a new
  # caller needs no change here and an unlisted one gets no rule.
  unit_text = {
    for k, u in var.services : k => join("\n", concat(u.command, values(u.environment)))
  }
  call_edges = merge([
    for target, t in var.services : {
      for caller, text in local.unit_text :
      "${caller}->${target}" => { caller = caller, target = target, port = t.port }
      if t.port != null && caller != target && strcontains(text, "//${target}:${t.port}")
    }
  ]...)

  # Units that open a Postgres connection: a DSN or backend-store secret, the feature store
  # password, an admin password, or a postgres:// URL in the environment. Everything else (the
  # scheduler talks to the API) gets no route to the database. The naming contract is in
  # docs/deploy-aws.md.
  db_secret_names = ["FEAST_PG_PW", "MLFLOW_BACKEND_STORE_URI"]
  db_units = toset([
    for k, u in var.services : k
    if u.master_password != null || anytrue([
      for n in keys(u.secrets) : endswith(n, "_DSN") || contains(local.db_secret_names, n)
      ]) || anytrue([
      for v in values(u.environment) : strcontains(v, "postgresql://") || strcontains(v, "postgres://")
    ])
  ])
}

resource "aws_vpc" "main" {
  cidr_block           = var.vpc_cidr
  enable_dns_support   = true
  enable_dns_hostnames = true
  tags                 = { Name = var.name }
}

resource "aws_subnet" "public" {
  count                   = var.azs
  vpc_id                  = aws_vpc.main.id
  availability_zone       = local.azs[count.index]
  cidr_block              = cidrsubnet(var.vpc_cidr, 4, count.index)
  map_public_ip_on_launch = false
  tags                    = { Name = "${var.name}-public-${local.azs[count.index]}" }
}

resource "aws_subnet" "private" {
  count                   = var.azs
  vpc_id                  = aws_vpc.main.id
  availability_zone       = local.azs[count.index]
  cidr_block              = cidrsubnet(var.vpc_cidr, 4, 4 + count.index)
  map_public_ip_on_launch = false
  tags                    = { Name = "${var.name}-private-${local.azs[count.index]}" }
}

resource "aws_subnet" "data" {
  count                   = var.azs
  vpc_id                  = aws_vpc.main.id
  availability_zone       = local.azs[count.index]
  cidr_block              = cidrsubnet(var.vpc_cidr, 4, 8 + count.index)
  map_public_ip_on_launch = false
  tags                    = { Name = "${var.name}-data-${local.azs[count.index]}" }
}

resource "aws_internet_gateway" "main" {
  vpc_id = aws_vpc.main.id
  tags   = { Name = var.name }
}

resource "aws_eip" "nat" {
  domain = "vpc"
  tags   = { Name = "${var.name}-nat" }
}

resource "aws_nat_gateway" "main" {
  allocation_id = aws_eip.nat.id
  subnet_id     = aws_subnet.public[0].id
  tags          = { Name = var.name }
  depends_on    = [aws_internet_gateway.main]
}

resource "aws_route_table" "public" {
  vpc_id = aws_vpc.main.id
  tags   = { Name = "${var.name}-public" }
}

resource "aws_route" "public_internet" {
  route_table_id         = aws_route_table.public.id
  destination_cidr_block = "0.0.0.0/0"
  gateway_id             = aws_internet_gateway.main.id
}

resource "aws_route_table" "private" {
  vpc_id = aws_vpc.main.id
  tags   = { Name = "${var.name}-private" }
}

resource "aws_route" "private_nat" {
  route_table_id         = aws_route_table.private.id
  destination_cidr_block = "0.0.0.0/0"
  nat_gateway_id         = aws_nat_gateway.main.id
}

# No aws_route for this table: the database tier cannot reach anything outside the VPC.
resource "aws_route_table" "data" {
  vpc_id = aws_vpc.main.id
  tags   = { Name = "${var.name}-data" }
}

resource "aws_route_table_association" "public" {
  count          = var.azs
  subnet_id      = aws_subnet.public[count.index].id
  route_table_id = aws_route_table.public.id
}

resource "aws_route_table_association" "private" {
  count          = var.azs
  subnet_id      = aws_subnet.private[count.index].id
  route_table_id = aws_route_table.private.id
}

resource "aws_route_table_association" "data" {
  count          = var.azs
  subnet_id      = aws_subnet.data[count.index].id
  route_table_id = aws_route_table.data.id
}

# A security group made here has no egress at all (the provider removes AWS's allow-all
# rule), so every egress below is explicit.
resource "aws_security_group" "alb" {
  name_prefix = "${var.name}-alb-"
  description = "Application load balancer"
  vpc_id      = aws_vpc.main.id
  tags        = { Name = "${var.name}-alb" }
  lifecycle { create_before_destroy = true }
}

# One group per service, so a compromised task reaches only what its own rules name. One-shots
# (run with aws ecs run-task) share a group of their own: they open no listener.
resource "aws_security_group" "unit" {
  for_each    = var.services
  name_prefix = "${var.name}-${each.key}-"
  description = "Fargate service ${each.key}"
  vpc_id      = aws_vpc.main.id
  tags        = { Name = "${var.name}-${each.key}" }
  lifecycle { create_before_destroy = true }
}

resource "aws_security_group" "one_shots" {
  name_prefix = "${var.name}-one-shots-"
  description = "Run-to-completion tasks"
  vpc_id      = aws_vpc.main.id
  tags        = { Name = "${var.name}-one-shots" }
  lifecycle { create_before_destroy = true }
}

resource "aws_security_group" "db" {
  name_prefix = "${var.name}-db-"
  description = "RDS instances"
  vpc_id      = aws_vpc.main.id
  tags        = { Name = "${var.name}-db" }
  lifecycle { create_before_destroy = true }
}

resource "aws_vpc_security_group_ingress_rule" "alb_https" {
  security_group_id = aws_security_group.alb.id
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
  cidr_ipv4         = "0.0.0.0/0"
}

resource "aws_vpc_security_group_ingress_rule" "alb_http" {
  security_group_id = aws_security_group.alb.id
  ip_protocol       = "tcp"
  from_port         = 80
  to_port           = 80
  cidr_ipv4         = "0.0.0.0/0"
}

# authenticate-cognito calls Cognito's token and userinfo endpoints.
resource "aws_vpc_security_group_egress_rule" "alb_https" {
  security_group_id = aws_security_group.alb.id
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
  cidr_ipv4         = "0.0.0.0/0"
}

resource "aws_vpc_security_group_egress_rule" "alb_to_services" {
  for_each                     = local.routed_services
  security_group_id            = aws_security_group.alb.id
  ip_protocol                  = "tcp"
  from_port                    = each.value.port
  to_port                      = each.value.port
  referenced_security_group_id = aws_security_group.unit[each.key].id
}

resource "aws_vpc_security_group_ingress_rule" "unit_from_alb" {
  for_each                     = local.routed_services
  security_group_id            = aws_security_group.unit[each.key].id
  ip_protocol                  = "tcp"
  from_port                    = each.value.port
  to_port                      = each.value.port
  referenced_security_group_id = aws_security_group.alb.id
}

# Service Connect: a caller reaches the port of the service it names, and nothing else.
resource "aws_vpc_security_group_ingress_rule" "unit_from_unit" {
  for_each                     = local.call_edges
  security_group_id            = aws_security_group.unit[each.value.target].id
  ip_protocol                  = "tcp"
  from_port                    = each.value.port
  to_port                      = each.value.port
  referenced_security_group_id = aws_security_group.unit[each.value.caller].id
  description                  = "${each.value.caller} calls ${each.value.target}"
}

resource "aws_vpc_security_group_egress_rule" "unit_to_unit" {
  for_each                     = local.call_edges
  security_group_id            = aws_security_group.unit[each.value.caller].id
  ip_protocol                  = "tcp"
  from_port                    = each.value.port
  to_port                      = each.value.port
  referenced_security_group_id = aws_security_group.unit[each.value.target].id
  description                  = "${each.value.caller} calls ${each.value.target}"
}

# ECR, Secrets Manager, CloudWatch Logs, S3 and the ALB's public key endpoint, via the NAT.
# Every unit needs it (the execution role fetches its secrets through this path), so the
# exposure is the same for each group; see docs/deploy-aws.md for the endpoint follow-up.
resource "aws_vpc_security_group_egress_rule" "unit_https" {
  for_each          = var.services
  security_group_id = aws_security_group.unit[each.key].id
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
  cidr_ipv4         = "0.0.0.0/0"
}

resource "aws_vpc_security_group_egress_rule" "one_shots_https" {
  security_group_id = aws_security_group.one_shots.id
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
  cidr_ipv4         = "0.0.0.0/0"
}

resource "aws_vpc_security_group_egress_rule" "unit_to_db" {
  for_each                     = local.db_units
  security_group_id            = aws_security_group.unit[each.key].id
  ip_protocol                  = "tcp"
  from_port                    = 5432
  to_port                      = 5432
  referenced_security_group_id = aws_security_group.db.id
}

resource "aws_vpc_security_group_egress_rule" "one_shots_to_db" {
  security_group_id            = aws_security_group.one_shots.id
  ip_protocol                  = "tcp"
  from_port                    = 5432
  to_port                      = 5432
  referenced_security_group_id = aws_security_group.db.id
}

# Security groups are stateful: replies need no egress rule on db.
resource "aws_vpc_security_group_ingress_rule" "db_from_unit" {
  for_each                     = local.db_units
  security_group_id            = aws_security_group.db.id
  ip_protocol                  = "tcp"
  from_port                    = 5432
  to_port                      = 5432
  referenced_security_group_id = aws_security_group.unit[each.key].id
  description                  = "Postgres from ${each.key}"
}

resource "aws_vpc_security_group_ingress_rule" "db_from_one_shots" {
  security_group_id            = aws_security_group.db.id
  ip_protocol                  = "tcp"
  from_port                    = 5432
  to_port                      = 5432
  referenced_security_group_id = aws_security_group.one_shots.id
  description                  = "Postgres from the one-shots"
}
