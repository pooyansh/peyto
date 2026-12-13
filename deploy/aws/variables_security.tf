# Security knobs. They sit in their own file so the main variables stay what the renderer writes.

variable "mlflow_allowed_cidrs" {
  description = <<-EOT
    Client networks (CIDR blocks) that may reach MLflow through the ALB, after the Cognito
    sign-in. MLflow has no authorization of its own and an ALB rule cannot check a Cognito group,
    so the ALB limits it by source address instead. Empty (the default) leaves the /mlflow rule
    matching no real client: MLflow is then reachable only from inside the VPC. Peyto does not
    read the champion from MLflow, but the registry's artifacts and tags still come from it.
  EOT
  type        = list(string)
  default     = []

  validation {
    condition     = alltrue([for c in var.mlflow_allowed_cidrs : can(cidrhost(c, 0)) && c != "0.0.0.0/0"])
    error_message = "mlflow_allowed_cidrs holds valid CIDR blocks, and never 0.0.0.0/0."
  }
}

variable "cognito_mfa" {
  description = "Cognito MFA: ON (default, authenticator app), OPTIONAL or OFF."
  type        = string
  default     = "ON"

  validation {
    condition     = contains(["ON", "OPTIONAL", "OFF"], var.cognito_mfa)
    error_message = "cognito_mfa is ON, OPTIONAL or OFF."
  }
}
