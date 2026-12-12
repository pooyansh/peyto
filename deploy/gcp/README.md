# GCP

Google Cloud is a planned deploy target. It comes after the first release, which deploys to AWS
only. Nothing here renders or creates a resource yet. What exists today is the deployment file: it
accepts `target: gcp`, checks it, and `peyto-deploy render` and `check` then stop with a message
saying the target is planned.

```yaml
version: 1
name: prod
target: gcp
secrets: {store: gcp}
sso: {provider: google}
gcp:
  project_id: peyto-prod
  region: northamerica-northeast1
```

Both fields of the `gcp` section are required, and the section is accepted only on this target.

## Service mapping

| Role | AWS target | GCP |
|---|---|---|
| Compute | ECS Fargate services and one-shot tasks | Cloud Run services, with Cloud Run jobs for one-shots and per-run models |
| Database | RDS for PostgreSQL 16 | Cloud SQL for PostgreSQL 16 |
| Object storage | S3 | Cloud Storage for the MLflow artifacts |
| Secrets | Secrets Manager | Secret Manager |
| Console sign-in | Cognito | Identity-Aware Proxy or Identity Platform |
| Images | ECR | Artifact Registry |

## What already works

- Secrets: `PEYTO_SECRETS=gcp` reads from Secret Manager, with the `secrets-gcp` extra installed.
- Migrations: `peyto-migrate --managed` handles a managed Cloud SQL instance.
- Image references: the image reference check is registry neutral, so `*-docker.pkg.dev` names
  pass.

## Open points

- Cloud Run gives a stopping instance a short grace period after SIGTERM, which may be less than
  a worker's `drain_seconds`.
- The MLflow artifact URI is `gs://`, and the extra that carries its client library is not
  chosen yet.
- How workload identity replaces long-lived credentials for each service.
