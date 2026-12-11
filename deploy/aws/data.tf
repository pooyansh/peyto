# Two RDS instances (storage topology decision): app (forecast_app, and mlflow created by
# peyto-migrate --managed) and features (peyto_features). Private, encrypted, TLS only. The
# admin password is RDS-managed: it lives in a Secrets Manager secret RDS rotates, never in
# state or in these files.

locals {
  pg_major = split(".", var.postgres_version)[0]
  databases = {
    app      = { db_name = "forecast_app", size = var.app_db }
    features = { db_name = "peyto_features", size = var.features_db }
  }
}

resource "aws_db_subnet_group" "data" {
  name       = "${var.name}-data"
  subnet_ids = aws_subnet.data[*].id
}

resource "aws_db_parameter_group" "main" {
  name_prefix = "${var.name}-pg${local.pg_major}-"
  family      = "postgres${local.pg_major}"

  parameter {
    name  = "rds.force_ssl"
    value = "1"
  }

  lifecycle { create_before_destroy = true }
}

resource "aws_db_instance" "app" {
  identifier                  = "${var.name}-app"
  engine                      = "postgres"
  engine_version              = var.postgres_version
  instance_class              = var.app_db.instance_class
  allocated_storage           = var.app_db.storage_gb
  multi_az                    = var.app_db.multi_az
  db_name                     = local.databases.app.db_name
  username                    = "peyto_admin"
  manage_master_user_password = true
  storage_encrypted           = true
  publicly_accessible         = false
  db_subnet_group_name        = aws_db_subnet_group.data.name
  parameter_group_name        = aws_db_parameter_group.main.name
  vpc_security_group_ids      = [aws_security_group.db.id]
  deletion_protection         = var.deletion_protection
  skip_final_snapshot         = !var.deletion_protection
  final_snapshot_identifier   = var.deletion_protection ? "${var.name}-app-final" : null
  backup_retention_period     = 7
  auto_minor_version_upgrade  = true
  copy_tags_to_snapshot       = true
}

resource "aws_db_instance" "features" {
  identifier                  = "${var.name}-features"
  engine                      = "postgres"
  engine_version              = var.postgres_version
  instance_class              = var.features_db.instance_class
  allocated_storage           = var.features_db.storage_gb
  multi_az                    = var.features_db.multi_az
  db_name                     = local.databases.features.db_name
  username                    = "peyto_admin"
  manage_master_user_password = true
  storage_encrypted           = true
  publicly_accessible         = false
  db_subnet_group_name        = aws_db_subnet_group.data.name
  parameter_group_name        = aws_db_parameter_group.main.name
  vpc_security_group_ids      = [aws_security_group.db.id]
  deletion_protection         = var.deletion_protection
  skip_final_snapshot         = !var.deletion_protection
  final_snapshot_identifier   = var.deletion_protection ? "${var.name}-features-final" : null
  backup_retention_period     = 7
  auto_minor_version_upgrade  = true
  copy_tags_to_snapshot       = true
}

locals {
  # The RDS-managed admin secrets, by the name used in `master_password` of a unit.
  master_secret_arn = {
    app      = aws_db_instance.app.master_user_secret[0].secret_arn
    features = aws_db_instance.features.master_user_secret[0].secret_arn
  }
}
