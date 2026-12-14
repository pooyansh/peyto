# Security knobs. They sit in their own file so the main variables stay what the renderer writes.

variable "mlflow_allowed_cidrs" {
  description = <<-EOT
    Client networks (CIDR blocks) that may reach MLflow through the ALB, after the Cognito
    sign-in. MLflow has no authorization of its own and an ALB rule cannot check a Cognito group,
    so the ALB limits it by source address instead. Empty (the default) leaves the /mlflow rule
    matching no real client: MLflow is then reachable only from inside the VPC. At most 3 blocks:
    an ALB rule allows 5 condition values in all and the path pattern uses 2. IPv6 is not
    accepted, and a block must be /8 or longer. Peyto does not read the champion from MLflow,
    but the registry's artifacts and tags still come from it.
  EOT
  type        = list(string)
  default     = []

  validation {
    condition     = length(var.mlflow_allowed_cidrs) <= 3
    error_message = "mlflow_allowed_cidrs holds at most 3 blocks (an ALB rule allows 5 condition values and the path pattern uses 2)."
  }

  validation {
    condition = alltrue([
      for c in var.mlflow_allowed_cidrs :
      can(cidrhost(c, 0)) && !strcontains(c, ":") && tonumber(split("/", c)[1]) >= 8
    ])
    error_message = "mlflow_allowed_cidrs holds valid IPv4 CIDR blocks of /8 or longer (no IPv6, never 0.0.0.0/0)."
  }
}

variable "cognito_mfa" {
  description = <<-EOT
    Cognito MFA: OPTIONAL (default), ON or OFF. Cognito cannot switch a pool to ON after it was
    created, so ON is a create-time choice: set it before the first apply, or recreate the pool.
    With OPTIONAL, people can still enrol an authenticator app.
  EOT
  type        = string
  default     = "OPTIONAL"

  validation {
    condition     = contains(["ON", "OPTIONAL", "OFF"], var.cognito_mfa)
    error_message = "cognito_mfa is ON, OPTIONAL or OFF."
  }
}
