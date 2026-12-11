terraform {
  required_version = ">= 1.9.0"
  required_providers {
    aws    = { source = "hashicorp/aws", version = "~> 6.0" }
    random = { source = "hashicorp/random", version = "~> 3.6" }
  }
  # Partial: bucket, key, region and use_lockfile come from -backend-config at the gated apply.
  # State encryption: TF_ENCRYPTION (docs/deploy-aws.md), never in these files.
  backend "s3" {}
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { "peyto:deployment" = var.name }
  }
}
