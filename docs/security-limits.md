# Known security limits

What peyto does not protect against today, so nobody assumes more than is there.

## Model execution

- **The subprocess executor is not a security boundary.** The child runs under the worker's uid
  in the worker's container. It can read the worker's environment (`/proc/<ppid>/environ`, where
  the connection strings are loaded from `*_FILE`), `/run/secrets/*` (mode 0644, a compose
  constraint) and it has the worker's network. Use it for your own plugins only. The `docker`
  executor (through the launcher) gives no network, a read-only root and no capabilities.
- **Model containers share a uid with the worker (10001).** Their disk use is checked only after
  a launch ends: `out/` is walked without following anything, symlinks, FIFOs, sockets and devices
  are refused, and the entry count, depth, artifact bytes and artifact files are capped
  (`docs/model-runner.md`, "Disk limits"). While it runs, a hostile plugin can still fill the runs
  volume. `disk_gib` is enforced on ECS (ephemeral storage) and on Docker only with
  `PEYTO_DOCKER_STORAGE_OPT=on`, where it covers the container layer and not `out/`.
- **Image builds** install public packages by name and version without hashes. Local wheels are
  installed with the index off, so a same-named PyPI package cannot replace them. Hash pinning
  of public packages (`--require-hashes`) needs a lock built from an index, which is not done.

## Network

- **AWS egress stays open over HTTPS.** Every service has its own security group, and ingress
  names one port and one caller (`docs/deploy-aws.md`, "Network rules between units"). But every
  service and one-shot keeps HTTPS egress to `0.0.0.0/0` through the NAT gateway, because Secrets
  Manager and the load balancer's key endpoint are reached that way. Only model tasks lose it, in
  `models.network: endpoints` mode, and DNS lookups through the VPC resolver stay a way out for
  them. The role trust conditions (`aws:SourceAccount`, and `aws:SourceArn` on task roles) are
  verified offline only.
- **Prefect and Marquez have no authentication** on the internal network. Any container on `app`
  can start flow runs or write lineage. The network is the boundary.
- **MLflow has no authorization.** Any service on the internal network can write to it. Its front
  door is admin-only (`docs/deploy.md`, `docs/deploy-aws.md`), and the champion is read from the
  promotion audit rather than MLflow's alias, but artifacts and tags in MLflow are still trusted
  as stored. On AWS its own security group admits only the load balancer and the units that
  name `http://mlflow:5000` (api, monitor, serve and the workers).

## Logging and audit (AWS)

No ALB access logs, VPC flow logs, RDS log exports or S3 access logging are configured. Turn
them on, and CloudTrail at the account level, before a live launch.

## Upgrading to audit-based champions

The champion is the latest DONE row of `core.promotions`, not MLflow's `@champion` alias. A
deployment that promoted models before this change has aliases but no audit rows, so after
upgrading run this once, before relying on serve or the workers:

```bash
peyto-api backfill-champions --dsn "$PEYTO_API_DSN"
```

It prints each spec it recorded (actor `backfill`) and skips specs that already have an audit
row. Until it runs, a model without an audited champion has no champion: serve refuses it and an
official predict fails with "no champion". Check the alias first if you do not trust who could
reach MLflow, since the command records whatever it finds. The running API never does this on its
own; it only closes PENDING promotions.
