# Azure

Azure is a planned deploy target. It comes after the first release, which deploys to AWS only.
Nothing here renders or creates a resource yet. What exists today is the deployment file: it
accepts `target: azure`, checks it, and `peyto-deploy render` and `check` then stop with a message
saying the target is planned.

```yaml
version: 1
name: prod
target: azure
secrets: {store: azure}
sso: {provider: entra}
azure:
  subscription_id: 00000000-0000-0000-0000-000000000000
  location: canadacentral
  resource_group: peyto-prod
```

All three fields of the `azure` section are required, and the section is accepted only on this
target.

## Service mapping

| Role | AWS target | Azure |
|---|---|---|
| Compute | ECS Fargate services and one-shot tasks | Container Apps, with Container Apps jobs for one-shots and per-run models |
| Database | RDS for PostgreSQL 16 | Azure Database for PostgreSQL Flexible Server |
| Object storage | S3 | Blob Storage or ADLS for the MLflow artifacts |
| Secrets | Secrets Manager | Key Vault |
| Console sign-in | Cognito | Microsoft Entra ID |
| Images | ECR | Azure Container Registry |

## What already works

- Secrets: `PEYTO_SECRETS=azure` reads from Key Vault, with the `secrets-azure` extra installed.
- Migrations: `peyto-migrate --managed` handles a managed Azure PostgreSQL server.
- Image references: the image reference check is registry neutral, so `*.azurecr.io` names pass.

## Open points

- How workload identity replaces long-lived credentials for each container app.
- Which MLflow artifact URI scheme to use (`wasbs://` or `abfss://`) and which extra carries its
  client library.
- The stop timeout of a Container Apps replica compared with a worker's `drain_seconds`.
