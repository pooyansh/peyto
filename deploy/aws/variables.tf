# One typed variable per key of the rendered terraform.tfvars.json (peyto-deploy render), plus
# start_services, which the runbook flips after the one-shots ran.

variable "name" {
  description = "Deployment name; prefixes every resource."
  type        = string
  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{0,19}$", var.name))
    error_message = "name: lower-case letters, digits and dashes, starting with a letter, at most 20 characters."
  }
}

variable "region" {
  description = "AWS region."
  type        = string
  default     = "ca-central-1"
}

variable "domain" {
  description = "Public host name of the front door, for example peyto.example.com."
  type        = string
}

variable "certificate_arn" {
  description = "ACM certificate of the domain, in the region. Null only with manage_dns."
  type        = string
  default     = null
  validation {
    condition     = var.manage_dns || var.certificate_arn != null
    error_message = "certificate_arn is needed unless manage_dns is true."
  }
}

variable "manage_dns" {
  description = "Create the Route 53 zone, records and the ACM certificate for the domain."
  type        = bool
  default     = false
}

variable "postgres_version" {
  description = "RDS PostgreSQL engine version (major, or major.minor); at least 16."
  type        = string
  default     = "16"
  validation {
    condition     = can(regex("^\\d+(\\.\\d+)?$", var.postgres_version)) && tonumber(split(".", var.postgres_version)[0]) >= 16
    error_message = "postgres_version must be 16 or newer (for example \"16\" or \"17.2\")."
  }
}

variable "vpc_cidr" {
  description = "IPv4 CIDR of the VPC; /16 leaves room for the three subnet tiers."
  type        = string
  default     = "10.40.0.0/16"
  validation {
    condition     = can(cidrhost(var.vpc_cidr, 0)) && tonumber(split("/", var.vpc_cidr)[1]) <= 16
    error_message = "vpc_cidr must be an IPv4 CIDR of /16 or larger."
  }
}

variable "azs" {
  description = "Number of availability zones (RDS subnet groups need at least two)."
  type        = number
  default     = 2
  validation {
    condition     = var.azs >= 2 && var.azs <= 3
    error_message = "azs must be 2 or 3."
  }
}

variable "deletion_protection" {
  description = "Protect the databases, Cognito pool and secrets; false allows destroy."
  type        = bool
  default     = true
}

variable "image_repository" {
  description = "Registry of the platform image; null uses the ECR repository this module makes."
  type        = string
  default     = null
}

variable "image_tag" {
  description = "Tag of the platform image."
  type        = string
}

variable "mlflow_image_tag" {
  description = "Tag of the MLflow image."
  type        = string
}

variable "app_db" {
  description = "The application database instance (forecast_app and mlflow)."
  type = object({
    instance_class = string
    storage_gb     = number
    multi_az       = bool
  })
}

variable "features_db" {
  description = "The feature store database instance (peyto_features)."
  type = object({
    instance_class = string
    storage_gb     = number
    multi_az       = bool
  })
}

variable "secret_prefix" {
  description = "Prefix of every Secrets Manager name, for example peyto/prod/."
  type        = string
}

variable "secret_names" {
  description = "Secret slots to create; values are written later by peyto-secrets."
  type        = list(string)
}

variable "rollout" {
  description = "Default gradual-update settings of every service. A unit may override the two percentages (the builtin scheduler runs 0 and 100 so two never run at once); the grace period applies to load-balanced services."
  type = object({
    minimum_healthy_percent           = number
    maximum_percent                   = number
    health_check_grace_period_seconds = number
  })
}

variable "services" {
  description = "Long-running units: one ECS service each."
  type = map(object({
    command         = list(string)
    environment     = map(string)
    secrets         = map(string)
    image           = string
    port            = number
    health_path     = string
    route           = string
    sso             = bool
    s3_artifacts    = bool
    s3_ingest       = bool
    master_password = string
    stop_timeout    = number

    minimum_healthy_percent = number
    maximum_percent         = number
    replicas                = number
    cpu                     = number
    memory                  = number
  }))
  validation {
    condition     = alltrue([for u in values(var.services) : contains(["platform", "mlflow"], u.image)])
    error_message = "services: image must be platform or mlflow."
  }
  validation {
    condition     = alltrue([for u in values(var.services) : u.route == null || contains(["api", "serve", "console", "mlflow"], coalesce(u.route, "-"))])
    error_message = "services: route must be null, api, serve, console or mlflow."
  }
  validation {
    condition     = alltrue([for u in values(var.services) : u.master_password == null || contains(["app", "features"], coalesce(u.master_password, "-"))])
    error_message = "services: master_password must be null, app or features."
  }
  validation {
    condition     = alltrue([for u in values(var.services) : u.route == null || (u.port != null && u.health_path != null)])
    error_message = "services: a routed service needs a port and a health_path."
  }
}

variable "one_shots" {
  description = "Run-to-completion units: a task definition each, started with aws ecs run-task."
  type = map(object({
    command         = list(string)
    environment     = map(string)
    secrets         = map(string)
    image           = string
    port            = number
    health_path     = string
    route           = string
    sso             = bool
    s3_artifacts    = bool
    s3_ingest       = bool
    master_password = string
    stop_timeout    = number

    minimum_healthy_percent = number
    maximum_percent         = number
    replicas                = number
    cpu                     = number
    memory                  = number
  }))
  validation {
    condition     = alltrue([for u in values(var.one_shots) : contains(["platform", "mlflow"], u.image)])
    error_message = "one_shots: image must be platform or mlflow."
  }
  validation {
    condition     = alltrue([for u in values(var.one_shots) : u.route == null])
    error_message = "one_shots: a one-shot has no route."
  }
  validation {
    condition     = alltrue([for u in values(var.one_shots) : u.master_password == null || contains(["app", "features"], coalesce(u.master_password, "-"))])
    error_message = "one_shots: master_password must be null, app or features."
  }
}

variable "start_services" {
  description = "false starts every service at desired_count 0 (first apply); true runs them."
  type        = bool
  default     = false
}

variable "models" {
  description = "Model containers launched by the workers (I-23). null: off."
  type = object({
    network      = string       # "endpoints" | "nat"
    worker_units = list(string) # services whose task role may start model tasks
    repository   = string       # an existing ECR repository name; null makes <name>/models
  })
  default = null
  validation {
    condition     = var.models == null || contains(["endpoints", "nat"], try(var.models.network, ""))
    error_message = "models.network must be endpoints or nat."
  }
  validation {
    condition     = var.models == null || alltrue([for u in try(var.models.worker_units, []) : contains(keys(var.services), u)])
    error_message = "models.worker_units must name services."
  }
}
