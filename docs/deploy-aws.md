# Deploying peyto to AWS

The `aws` target runs the same image on ECS Fargate (ARM64), with two RDS PostgreSQL instances, an
S3 bucket for MLflow artifacts, Secrets Manager, an Application Load Balancer and Cognito for
sign-in. `peyto-deploy render` turns a deployment file into `terraform.tfvars.json`, and the
OpenTofu module in `deploy/aws` turns that into resources. Every step up to the first apply is
checked offline (`tofu validate` and `tofu test` with a mocked provider, see Offline checks). A
real apply needs an AWS account and the account owner's go-ahead, and this document describes it
but nothing in the repository runs it.

## From the cloud rehearsal to AWS

| Cloud rehearsal | AWS |
|---|---|
| Caddy | Application Load Balancer with one HTTPS listener and path rules |
| Dex and oauth2-proxy | Cognito user pool, signed in by the load balancer (`authenticate-cognito`) |
| MinIO | S3 bucket with the AWS-managed KMS key |
| Secret files and the keychain | Secrets Manager, read by each task's own execution role |
| Docker networks | Public, private and data subnets with security groups |
| Container names (`api:8000`) | ECS Service Connect, with the same names and ports |
| `docker compose up` | ECS services, one per unit, started by `start_services` |
| One-shot containers (`migrate`, `bootstrap-key`) | Task definitions started with `aws ecs run-task` |

The routes match the rehearsal. `/v1/online/*` goes to serve, `/v1/*` and `/healthz` go to the API,
and both keep API keys with no sign-in. The interactive API docs (`/docs`, `/redoc` and
`/openapi.json`) are not routed: the load balancer would hand them to the console sign-in, so
reach them from inside the VPC or on a local stack. The console (everything else) passes
through the Cognito sign-in first. `/mlflow/*` does too, but MLflow has no authorization and a
listener rule cannot check a Cognito group, so the rule also requires a source address from the
`mlflow_allowed_cidrs` variable (`deploy/aws/variables_security.tf`). It is empty by default, which
matches no real client: MLflow is then reachable only from inside the VPC. Set it to your admin
network to open the UI (at most 3 IPv4 blocks of /8 or longer, because an ALB rule allows 5 condition
values). Cognito MFA is `OPTIONAL` by default. `cognito_mfa = "ON"` can only be chosen when the
user pool is created (Cognito cannot switch an existing pool to ON), so set it before the first apply. The console runs with `PEYTO_CONSOLE_AUTH=alb`: it trusts only
the identity the load balancer signs, and a person whose Cognito group maps to no role is refused.

## Prerequisites

- OpenTofu 1.9 or newer, or Docker, because `scripts/tofu` runs OpenTofu 1.13 from a container
  and every `tofu` command below works with that wrapper in its place.
- AWS CLI v2 and an IAM Identity Center profile (`aws sso login --profile peyto`).
- Docker with buildx, to push the images.
- A domain. Either an ACM certificate in the region that you issued for it, or `manage_dns` (see
  The domain and the certificate).
- The `deploy` and `secrets-aws` extras of peyto (`uv sync --extra deploy --extra secrets-aws`).

A rough monthly cost, as an estimate and not a quote, for the default region (`ca-central-1`) and
the example file. The lean sizing, with one task per unit and `db.t4g.micro` databases in one
availability zone, is about 200 USD. The largest part is Fargate, followed by the databases, the
NAT gateway and the load balancer. Doubling the replicas and moving to larger databases lands at
300 to 400 USD. Transfer, logs, S3, ECR and Secrets Manager are a small part of either.

## The deployment file

`deploy/examples/aws.peyto.deploy.yaml` is the starting point. Copy it, set `name`,
`front_door.host`, the `aws` section and the replicas, and keep the copy out of the repository
(`/peyto.deploy.yaml` is git-ignored).

| Setting | Meaning |
|---|---|
| `aws.region` | Defaults to `ca-central-1`. |
| `aws.certificate_arn` | An ACM certificate of the host, in the region. Not needed with `manage_dns`. |
| `aws.manage_dns` | Default `false`. When `true` the module creates the Route 53 zone, the certificate and the alias record. |
| `aws.postgres_version` | RDS engine version, default `16`, never older than 16. |
| `aws.app_db`, `aws.features_db` | `instance_class`, `storage_gb` and `multi_az` of each instance. |
| `aws.azs`, `aws.vpc_cidr` | Two or three zones, and the network range. |
| `aws.deletion_protection` | Default `true`. Protects the databases, the user pool and the load balancer. |

### The domain and the certificate

With `manage_dns: false` you bring the certificate, and after the apply you create a CNAME from
the host to the `alb_dns_name` output.

With `manage_dns: true` the module makes a Route 53 zone named after `front_door.host`, requests a
DNS-validated certificate in it, waits for validation and points the host at the load balancer.
The zone is new, so delegate the host to it first: add an NS record for the host in the parent
zone with the values of the `dns_name_servers` output. The validation can only finish once that
delegation exists, so on the first apply run `tofu apply -target=aws_route53_zone.main` first,
create the NS record, and then apply the rest.

## State bucket and encryption

State holds the Cognito client secret and database endpoints, so encrypt it on the client. Create
one versioned, encrypted S3 bucket by hand (once), and a KMS key for the state. Nothing of this is
in the module.

```bash
export TF_ENCRYPTION='
key_provider "aws_kms" "state" {
  kms_key_id = "alias/peyto-tofu-state"
  region     = "ca-central-1"
  key_spec   = "AES_256"
}
method "aes_gcm" "state" {
  keys = key_provider.aws_kms.state
}
state {
  method   = method.aes_gcm.state
  enforced = true
}
plan {
  method   = method.aes_gcm.state
  enforced = true
}
'
```

The backend is partial. Its values come from `-backend-config` at `init` time, and
`use_lockfile = true` locks the state in the bucket.

```bash
tofu -chdir=deploy/aws init \
  -backend-config="bucket=example-peyto-tofu-state" \
  -backend-config="key=prod/terraform.tfstate" \
  -backend-config="region=ca-central-1" \
  -backend-config="use_lockfile=true"
```

## Render and plan

```bash
uv run peyto-deploy -c prod.peyto.deploy.yaml render
tofu -chdir=deploy/aws plan \
  -var-file="$PWD/build/deploy/prod/terraform.tfvars.json" -out=prod.tfplan
```

Read the plan. It is what the account owner approves. The files `*.tfplan`, `*.tfstate*` and
`deploy/aws/.terraform/` are git-ignored.

## Apply

This step changes a real account.

```bash
tofu -chdir=deploy/aws apply prod.tfplan
```

It creates everything with every service at zero tasks (`start_services` is `false`). Nothing runs
before the images, secrets and one-shots below are in place.

## Images

```bash
aws ecr get-login-password --region ca-central-1 \
  | docker login --username AWS --password-stdin "$(tofu -chdir=deploy/aws output -raw ecr_platform_url | cut -d/ -f1)"
docker buildx build --platform linux/arm64 \
  -t "$(tofu -chdir=deploy/aws output -raw ecr_platform_url):0.1.0" --push .
docker buildx build --platform linux/arm64 \
  -t "$(tofu -chdir=deploy/aws output -raw ecr_mlflow_url):3.18.0" --push deploy/mlflow
```

The tags are the `image.tag` and `image.mlflow_tag` of the deployment file, and the repositories
refuse to overwrite a tag. The upstream MLflow image has a `linux/arm64` build, so both images run
on ARM64. The platform image carries `/etc/peyto/monitoring.yaml`, the monitor's alert rules.

## Model images and model runs

With `models.executor: ecs` (example: `deploy/examples/aws-ecs.peyto.deploy.yaml`) a model that
is not installed in the platform image, or that asks for isolation, runs in its own Fargate task.
The workers start the tasks themselves; nothing else needs a secret, because the task has no IAM
role. Render and apply as usual: the module then adds the `models` subnets, an EFS file system
for run directories, the `<name>/models` ECR repository, the model execution role and the
workers' scoped rights.

Build and push the images (the platform here is `linux/arm64`, the default for an ECR repository):

```bash
aws ecr get-login-password --region ca-central-1 \
  | docker login --username AWS --password-stdin "$(tofu -chdir=deploy/aws output -raw ecr_models_url | cut -d/ -f1)"
repo="$(tofu -chdir=deploy/aws output -raw ecr_models_url)"
peyto-model base build --repository "$repo"
peyto-model image build --plugin my_plugin --repository "$repo" \
  --base "$repo@sha256:<base digest printed above>" \
  --api https://<host> --key-file <api key file>
```

**`models.network`.** `endpoints` (the default) gives the model subnets no default route, so
nothing in them can open a connection to the internet. They reach ECR, CloudWatch Logs and the
ECR layer bucket through VPC endpoints: about $45 a month for 2 AZs, and the services' own ECR
and Logs traffic uses the same endpoints. The interface endpoints carry a policy: ECR admits
principals of this account only, and Logs takes only log events for this deployment's
`/peyto/<name>/*` groups, so a model task cannot use them to reach another account. `nat` routes
the model subnets through the NAT gateway, so a model container can reach the internet over
HTTPS; use it only when you trust the plugins. In both modes a model task has no ingress and no
route to Postgres.

**Known limit: DNS.** "No route out" is about connections. The VPC resolver still answers DNS
queries from the model subnets, and a plugin that wants to leak data can encode it in lookups of
a name it controls. Route 53 Resolver DNS Firewall (an allow-list of the names a model task may
resolve) would close this; it is a follow-up and is not in the module.

**Run directories and integrity.** Each image digest has its own EFS access point
(`/runs/<digest12>`), so a task sees the runs of its own image and no other image. It can still
read and write other runs of the same image, so a run could tamper with another run's output
before it is registered. The mitigations are a single tenant, no egress, prompt cleanup and the
worker validating every output it reads.

**What IAM does not bound.** RunTask lets the caller choose `networkConfiguration`, so IAM does
not force the models subnets or group: a compromised worker could start one of our model task
definitions in another security group. That gains little (the task has no role and no secrets, and
the attacker already holds the worker's credentials), and `RegisterTaskDefinition` cannot be
scoped, but registered families outside `<name>-model-*` cannot be run or given another role.

**Latency.** Fargate does not cache images: a container start takes 30 to 180 seconds. An
image-only model on a tight grid (for example 10 minutes) can miss its deadline. There is no GPU
on Fargate.

**First check (gated, not run by the offline suite).** Train one tiny image-only model, then:

```bash
aws ecs list-tasks --cluster prod --started-by peyto-prod --desired-status STOPPED
aws ecs describe-tasks --cluster prod --tasks <arn>   # stopCode, exit code, no task role
aws logs tail /peyto/prod/models --since 1h
```

Also check whether ECS network condition keys exist by now and can tighten RunTask to the models
subnets and group, and that a task-level cpu/memory override in RunTask is accepted below the
registered task size (the definitions are registered at 4 vCPU / 30 GiB).

## Network rules between units

Every service has its own security group, and the one-shots share another. Nothing admits a whole
group: each ingress rule names one TCP port and one caller.

- The load balancer reaches each routed service (api, serve, console, mlflow) on its port.
- A service reaches another only when its command or environment names it by its Service
  Connect address (`http://mlflow:5000`, `--api http://api:8000`). Today that is api, monitor,
  serve and the workers calling MLflow, and the scheduler calling the API. The console, and a
  worker calling the API, get no rule.
- Postgres (5432) admits the services that hold a database secret (a `*_DSN`, the MLflow backend
  store or the feature store password) and the one-shots; the scheduler has no route to it.
- NFS (2049) is open to the model workers and the model tasks only. A model task has no ingress.

Every service and one-shot still has HTTPS egress to `0.0.0.0/0` through the NAT gateway (also in
`endpoints` mode, where only the model tasks lose it): the execution role fetches Secrets Manager
values on that path, and the console fetches the load balancer's public keys. Closing it needs
interface endpoints for Secrets Manager, and an answer for the load balancer key endpoint, which
has none; it is left for later. `run_task_network` uses the one-shot group, and
`service_security_group_ids` lists the others.

### How a unit gets its rules

The rules follow names, so a unit has to use them:

- A unit reaches Postgres when `master_password` is set, or a secret name ends in `_DSN` or is
  `FEAST_PG_PW` or `MLFLOW_BACKEND_STORE_URI`, or an environment value holds a `postgresql://` or
  `postgres://` URL. A unit that gets its connection some other way gets no rule.
- A unit calls a service when its command or environment contains `//<service>:<port>` (the Service
  Connect address, for example `http://mlflow:5000`).

There is no per-unit override yet; a unit that needs another route has to follow these names.

### Upgrading a stack that has the shared group

Moving an existing stack from the one shared services group to the per-unit groups replaces the
group on every service, and the old group's rules go while the new ones are created. In one apply
the tasks can lose Postgres or east-west connectivity for a while. Either accept a short outage, or
apply in two steps: first `tofu apply -target` the new groups and their rules
(`aws_security_group.unit`, `aws_security_group.one_shots`, the `aws_vpc_security_group_*` rules),
then the rest, so the services move to their new groups once the rules exist. No deployment exists
yet that needs this.

### Role trust conditions

The task roles trust ECS only with `aws:SourceAccount` and an `aws:SourceArn` of
`arn:aws:ecs:<region>:<account>:*`; the execution roles (also the model execution role) carry only
`aws:SourceAccount`, because the source ARN of the agent that assumes them is not verified. Both
conditions are checked offline only. Verify them in the gated live launch: start a service, a
one-shot and a model task, and confirm they assume their roles and pull secrets and images.

## Secrets

The module creates one empty slot per secret under `peyto/<name>/`. `peyto-secrets` fills them
from your own sign-in, so no value passes through OpenTofu or its state.

```bash
export AWS_PROFILE=peyto
aws sso login
tofu -chdir=deploy/aws output -json > build/deploy/prod/outputs.json
uv run peyto-secrets -c prod.peyto.deploy.yaml init \
  --tofu-outputs build/deploy/prod/outputs.json
```

It writes role passwords, the two API keys and every database login (`sslmode=require`), built
from the two database endpoints. It never prints a value, and it keeps existing values, so it is
safe to run again. The RDS administrator password is not among them: RDS manages it and rotates
it, and the one-shots that need it read it from the RDS secret.

## The one-shots

Run these in order. Each is a task definition, started on the cluster in the private subnets.

1. `migrate-app`
2. `migrate-features`
3. `bootstrap-admin-key`
4. `bootstrap-scheduler-key`
5. `feast-apply`

```bash
cluster="$(tofu -chdir=deploy/aws output -raw cluster_name)"
network="$(tofu -chdir=deploy/aws output -raw run_task_network)"
task="$(aws ecs run-task --cluster "$cluster" --launch-type FARGATE \
  --task-definition prod-migrate-app --network-configuration "$network" \
  --query 'tasks[0].taskArn' --output text)"
aws ecs wait tasks-stopped --cluster "$cluster" --tasks "$task"
aws ecs describe-tasks --cluster "$cluster" --tasks "$task" \
  --query 'tasks[0].containers[0].exitCode'
```

The task definition of a unit is `<name>-<unit>`, and the `one_shot_task_definitions` output lists
them. An exit code other than 0 stops the sequence. The container's log is the CloudWatch group
`/peyto/<name>/<unit>`. The two migrations run with `--managed`, because the RDS administrator is
not a superuser, and they set the role passwords from the secrets. Running a migration again is
safe.

## Start

```bash
tofu -chdir=deploy/aws apply \
  -var-file="$PWD/build/deploy/prod/terraform.tfvars.json" -var start_services=true
```

## DNS and users

Without `manage_dns`, create a CNAME from the host to the `alb_dns_name` output. Cognito allows no
self sign-up, so create each person and put them in a group. The groups are `peyto-viewer`,
`peyto-approver` and `peyto-admin`.

```bash
pool="$(tofu -chdir=deploy/aws output -raw cognito_user_pool_id)"
aws cognito-idp admin-create-user --user-pool-id "$pool" --username person@example.com
aws cognito-idp admin-add-user-to-group --user-pool-id "$pool" \
  --username person@example.com --group-name peyto-admin
```

## Check

```bash
uv run peyto-deploy -c prod.peyto.deploy.yaml check --live
```

It requests `/healthz` (expects 200) and the console and MLflow addresses (expect a redirect to
the Cognito sign-in). It uses the public certificate store.

## Loading data

The `load` one-shot runs `peyto-load` as `feature_loader` inside the network, so the private
feature store never needs to be opened. Its task role can only read the `ingest/` prefix of the
artifact bucket.

```bash
aws s3 cp obs.parquet "$(tofu -chdir=deploy/aws output -raw ingest_uri)obs.parquet"
uri="$(tofu -chdir=deploy/aws output -raw ingest_uri)obs.parquet"
aws ecs run-task --cluster "$cluster" --launch-type FARGATE \
  --task-definition prod-load --network-configuration "$network" \
  --overrides '{"containerOverrides":[{"name":"load","command":["peyto-load","--dataset","target_daily","--file","'"$uri"'","--loaded-at","2026-12-10T00:00:00Z"]}]}'
```

Wait for the task and read its exit code as above.

## Updating a running deployment

Push a new image tag, change `image.tag`, render, plan and apply. ECS then replaces the tasks one
service at a time.

- Every service keeps its full capacity during a deployment. A new task starts and has to be
  healthy before an old one stops (100 percent minimum healthy, 200 percent maximum). A service
  behind the load balancer gets 60 seconds of grace before a failing health check counts.
- A deployment that does not become healthy rolls back by itself (the circuit breaker).
- A worker gets `drain_seconds + 15` seconds between SIGTERM and being killed (the ECS
  `stopTimeout`, 105 seconds with the default drain of 90). It stops claiming jobs and lets the one
  it has run for `drain_seconds`. If that job is still running then, the worker hands it back to the
  queue at once and another worker runs it again from the start. The hand-back is a preemption and
  does not spend one of the job's three attempts. A job preempted 10 times is failed.
- Fargate caps `stopTimeout` at 120 seconds, so `drain_seconds` is at most 105 on aws and the
  deployment file is refused above that. Jobs that regularly run longer than that are handed back
  on every deploy; the monitor's `job_durations` alert names them and suggests a value (see
  [deploy.md](deploy.md), Worker drain and preemption). Set it per queue with
  `services.worker_exp.drain_seconds` and `services.worker_inf.drain_seconds`.
- A rolling update runs the old and the new code side by side, so a migration only adds columns,
  tables and functions. Removals ship in a later release, once no running version uses the old
  objects. Run the migration one-shots before the services are replaced.

Canary releases for code and models are not part of this phase.

## Rotation

In this order.

1. `uv run peyto-secrets -c prod.peyto.deploy.yaml init --force --tofu-outputs build/deploy/prod/outputs.json`
   writes new values into every slot.
2. Run the `migrate-app` and `migrate-features` one-shots again. Their commands carry
   `--managed --set-passwords <roles>`, so Postgres takes the new role passwords.
3. Run `bootstrap-admin-key` and `bootstrap-scheduler-key` again. They register the new keys and
   set the keys they replace to end after the grace period: 24 hours, or `PEYTO_BOOTSTRAP_GRACE`
   (for example `2h`) set in the task's environment.
4. Restart every service so each task reads the new values.

```bash
aws ecs update-service --cluster "$cluster" --service api --force-new-deployment
```

5. After the grace period the old keys get 401. To end them sooner, once the services run on the
   new keys, find the ids with `peyto-api list-keys --principal admin` (and `scheduler`) and run
   `peyto-api revoke-key ID` as a one-off task (`run-task --overrides` with that command and the
   `PEYTO_API_DSN` of the `api` service). The revocation is audited in `core.api_key_events`, and
   the last active admin key is refused without `--force`.

Keys bootstrapped before this behaviour existed carry no bootstrap mark, and a rotation does not
end them. Run `bootstrap-admin-key` and `bootstrap-scheduler-key` once with the current secrets
before the first `init --force`: registering the same key again marks it. Otherwise revoke the
old keys once by hand as in step 5. See API keys in
`docs/deploy.md`. The RDS administrator password rotates on its own and needs no step here.

## Offline checks

```bash
scripts/tofu -chdir=deploy/aws init -backend=false -input=false
scripts/tofu -chdir=deploy/aws validate
scripts/tofu -chdir=deploy/aws test \
  -var-file=../../tests/unit/deploy/golden/aws/terraform.tfvars.json
```

`tofu test` uses a mocked AWS provider, so it needs no account, credentials or network except the
one-time download of the provider. The test suite `tests/unit/deploy/test_aws_module.py` runs the
same commands through `scripts/tofu` and skips when Docker is not available. It also runs the
suite with `tests/unit/deploy/golden/aws-ecs/terraform.tfvars.json` (models on); the model tests in
`tests/models.tftest.hcl` cover both `models.network` modes.

## Teardown

Set `aws.deletion_protection` to `false`, render and apply, so the databases, the user pool and
the load balancer lose their protection, and then destroy.

```bash
tofu -chdir=deploy/aws destroy \
  -var-file="$PWD/build/deploy/prod/terraform.tfvars.json"
```

Secrets are deleted at once when protection is off, and kept for 30 days when it is on.
