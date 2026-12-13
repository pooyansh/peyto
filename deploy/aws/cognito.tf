# People sign in through Cognito, which the ALB calls (authenticate-cognito). External
# identity providers join later as Cognito federation, so the ALB configuration stays.
# The client secret lives in state only, which TF_ENCRYPTION covers.

data "aws_caller_identity" "current" {}

resource "aws_cognito_user_pool" "main" {
  name                     = var.name
  username_attributes      = ["email"]
  auto_verified_attributes = ["email"]
  mfa_configuration        = var.cognito_mfa
  deletion_protection      = var.deletion_protection ? "ACTIVE" : "INACTIVE"

  admin_create_user_config {
    allow_admin_create_user_only = true
  }

  software_token_mfa_configuration {
    enabled = true
  }

  password_policy {
    minimum_length    = 12
    require_lowercase = true
    require_uppercase = true
    require_numbers   = true
    require_symbols   = true
  }
}

resource "aws_cognito_user_pool_domain" "main" {
  domain       = "${var.name}-peyto-${data.aws_caller_identity.current.account_id}"
  user_pool_id = aws_cognito_user_pool.main.id
}

resource "aws_cognito_user_pool_client" "alb" {
  name                                 = "${var.name}-alb"
  user_pool_id                         = aws_cognito_user_pool.main.id
  generate_secret                      = true
  allowed_oauth_flows_user_pool_client = true # without it Cognito rejects the ALB's authorize call
  allowed_oauth_flows                  = ["code"]
  allowed_oauth_scopes                 = ["openid", "email", "profile"]
  callback_urls                        = ["https://${var.domain}/oauth2/idpresponse"]
  supported_identity_providers         = ["COGNITO"]
}

# Ready for when groups reach the console (cognito:groups in the access token).
resource "aws_cognito_user_group" "role" {
  for_each     = toset(["peyto-viewer", "peyto-approver", "peyto-admin"])
  name         = each.key
  user_pool_id = aws_cognito_user_pool.main.id
}

locals {
  cognito_issuer = "https://cognito-idp.${var.region}.amazonaws.com/${aws_cognito_user_pool.main.id}"
}
