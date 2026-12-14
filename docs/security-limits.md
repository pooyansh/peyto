# Known security limits

What peyto does not protect against today, so nobody assumes more than is there.

## Model execution

- **The subprocess executor is not a security boundary.** The child runs under the worker's uid
  in the worker's container. It can read the worker's environment (`/proc/<ppid>/environ`, where
  the connection strings are loaded from `*_FILE`), `/run/secrets/*` (mode 0644, a compose
  constraint) and it has the worker's network. Use it for your own plugins only. The `docker`
  executor (through the launcher) gives no network, a read-only root and no capabilities.
- **Model containers share a uid with the worker (10001)** and their disk use is not limited
  (`disk_gib` is not enforced) beyond the forecast and fold byte budgets. A hostile plugin can
  fill the runs volume. Output files are checked for symlinks but a FIFO in `out/` can still
  stall a worker. These need changes in the executor and are tracked as follow-ups.
- **Image builds** install public packages by name and version without hashes. Local wheels are
  installed with the index off, so a same-named PyPI package cannot replace them. Hash pinning
  of public packages (`--require-hashes`) needs a lock built from an index, which is not done.

## Network

- **The AWS network is flat.** All ECS services share one security group that allows every
  port between them and HTTPS out to the internet. A compromised worker or serve task can reach
  MLflow, the API and the scheduler directly. Per-service security groups and VPC endpoints
  (instead of NAT egress) come with the ECS executor work (review item M4).
- **Prefect and Marquez have no authentication** on the internal network. Any container on `app`
  can start flow runs or write lineage. The network is the boundary.
- **MLflow has no authorization.** Any service on the internal network can write to it. Its front
  door is admin-only (`docs/deploy.md`, `docs/deploy-aws.md`), and the champion is read from the
  promotion audit rather than MLflow's alias, but artifacts and tags in MLflow are still trusted
  as stored. Give it its own security group when the network is split.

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
