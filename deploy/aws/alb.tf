# One ALB, one HTTPS listener. api and serve use API keys (no SSO). The console and MLflow pass
# through authenticate-cognito first. Everything else gets a fixed 404.

locals {
  routes = {
    serve = { priority = 10, paths = ["/v1/online/*"] }
    # /docs, /redoc and /openapi.json are not routed: the interactive docs stay inside the VPC.
    api     = { priority = 20, paths = ["/v1/*", "/healthz"] }
    mlflow  = { priority = 30, paths = ["/mlflow", "/mlflow/*"] }
    console = { priority = 40, paths = ["/*"] }
  }
  # route name -> the service behind it
  route_service = { for k, u in local.routed_services : u.route => k }
  active_routes = { for r, k in local.route_service : r => merge(local.routes[r], { service = k }) }

  # The listener needs a validated certificate: the user's, or the one the module requests.
  certificate_arn = var.manage_dns ? one(aws_acm_certificate_validation.main[*].certificate_arn) : var.certificate_arn
}

resource "aws_lb" "main" {
  name                       = substr("${var.name}-alb", 0, 32)
  load_balancer_type         = "application"
  internal                   = false
  subnets                    = aws_subnet.public[*].id
  security_groups            = [aws_security_group.alb.id]
  drop_invalid_header_fields = true
  enable_deletion_protection = var.deletion_protection
}

resource "aws_lb_target_group" "unit" {
  for_each             = local.routed_services
  name_prefix          = substr(var.name, 0, 6) # at most 6 characters; AWS appends a suffix
  vpc_id               = aws_vpc.main.id
  target_type          = "ip"
  protocol             = "HTTP"
  port                 = each.value.port
  deregistration_delay = 30

  health_check {
    path    = each.value.health_path
    matcher = "200"
  }

  # A changed port or protocol replaces the group, and its name is generated, so the new one can
  # exist beside the old one while the service moves over.
  lifecycle { create_before_destroy = true }
}

resource "aws_lb_listener" "https" {
  load_balancer_arn = aws_lb.main.arn
  port              = 443
  protocol          = "HTTPS"
  ssl_policy        = "ELBSecurityPolicy-TLS13-1-2-2021-06"
  certificate_arn   = local.certificate_arn

  default_action {
    type = "fixed-response"
    fixed_response {
      content_type = "text/plain"
      message_body = "not found"
      status_code  = "404"
    }
  }
}

resource "aws_lb_listener" "http" {
  load_balancer_arn = aws_lb.main.arn
  port              = 80
  protocol          = "HTTP"

  default_action {
    type = "redirect"
    redirect {
      port        = "443"
      protocol    = "HTTPS"
      status_code = "HTTP_301"
    }
  }
}

resource "aws_lb_listener_rule" "route" {
  for_each     = local.active_routes
  listener_arn = aws_lb_listener.https.arn
  priority     = each.value.priority

  dynamic "action" {
    for_each = var.services[each.value.service].sso ? [1] : []
    content {
      type  = "authenticate-cognito"
      order = 1
      authenticate_cognito {
        user_pool_arn       = aws_cognito_user_pool.main.arn
        user_pool_client_id = aws_cognito_user_pool_client.alb.id
        user_pool_domain    = aws_cognito_user_pool_domain.main.domain
      }
    }
  }

  action {
    type             = "forward"
    order            = 2
    target_group_arn = aws_lb_target_group.unit[each.value.service].arn
  }

  condition {
    path_pattern {
      values = each.value.paths
    }
  }

  # MLflow has no authorization and a listener rule cannot check a Cognito group, so the rule
  # also requires a source address from mlflow_allowed_cidrs. With none, the address is in
  # TEST-NET-1 (RFC 5737), which no real client has: /mlflow then falls through to the console
  # rule, and MLflow stays reachable from inside the VPC only.
  dynamic "condition" {
    for_each = each.key == "mlflow" ? [1] : []
    content {
      source_ip {
        values = length(var.mlflow_allowed_cidrs) > 0 ? var.mlflow_allowed_cidrs : ["192.0.2.1/32"]
      }
    }
  }
}

# manage_dns: a Route 53 zone for the domain (delegate it from the parent zone using the
# name_servers output), a DNS-validated ACM certificate and an alias to the ALB.
resource "aws_route53_zone" "main" {
  count         = var.manage_dns ? 1 : 0
  name          = var.domain
  force_destroy = !var.deletion_protection
}

resource "aws_acm_certificate" "main" {
  count             = var.manage_dns ? 1 : 0
  domain_name       = var.domain
  validation_method = "DNS"
  lifecycle { create_before_destroy = true }
}

# One domain name, so one validation record; a static count keeps the plan known.
resource "aws_route53_record" "cert_validation" {
  count   = var.manage_dns ? 1 : 0
  zone_id = aws_route53_zone.main[0].zone_id
  name    = tolist(aws_acm_certificate.main[0].domain_validation_options)[0].resource_record_name
  type    = tolist(aws_acm_certificate.main[0].domain_validation_options)[0].resource_record_type
  records = [tolist(aws_acm_certificate.main[0].domain_validation_options)[0].resource_record_value]
  ttl     = 60
}

resource "aws_acm_certificate_validation" "main" {
  count                   = var.manage_dns ? 1 : 0
  certificate_arn         = aws_acm_certificate.main[0].arn
  validation_record_fqdns = [aws_route53_record.cert_validation[0].fqdn]
}

resource "aws_route53_record" "alb" {
  count   = var.manage_dns ? 1 : 0
  zone_id = aws_route53_zone.main[0].zone_id
  name    = var.domain
  type    = "A"

  alias {
    name                   = aws_lb.main.dns_name
    zone_id                = aws_lb.main.zone_id
    evaluate_target_health = true
  }
}
