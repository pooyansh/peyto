# One empty Secrets Manager secret per rendered name. There is no secret version resource
# on purpose: values are written by `peyto-secrets init --store aws` from the developer's
# SSO session, so no secret value ever passes through this module or its state.

resource "aws_secretsmanager_secret" "this" {
  for_each                = toset(var.secret_names)
  name                    = "${var.secret_prefix}${each.key}"
  recovery_window_in_days = var.deletion_protection ? 30 : 0
}
