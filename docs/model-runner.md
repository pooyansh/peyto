# The model runner contract

A model run is one fit, one incremental fit, one predict, or one batch of backtest folds for a
single model. The worker reads the features, keeps the lease and publishes results. Everything
that imports a plugin goes through an executor, and an executor talks to `peyto-model-runner`
with the files described here. This page is for plugin authors and for anyone adding an executor.

The contract version is `1.0`. A reader supports a set of major versions (today `{1}`); minor
versions only add optional fields, and a reader ignores keys it does not know. A runner given an
unknown major exits with code 2.

## Executors

| Executor | Setting | What it does |
|---|---|---|
| in-process | `PEYTO_EXECUTOR=inprocess` (default) | Calls the plugin inside the worker. Nothing is written to disk, and a plugin's own exception reaches the handler unchanged. |
| subprocess | `PEYTO_EXECUTOR=subprocess` | Runs `peyto-model-runner` in a child process through the run directory. The child's environment is cut to `PATH`, `HOME=/tmp` and `PYTHONUNBUFFERED`, so a plugin does not receive the worker's connection strings by accident. This is not a security boundary (see below). |
| launcher | `PEYTO_EXECUTOR=launcher`, `PEYTO_LAUNCHER_URL`, `PEYTO_LAUNCHER_TOKEN` (or `_FILE`), `PEYTO_RUNS_DIR` | Asks `peyto-launcher`, the only service that holds the Docker socket, to start the run as a container from a fixed template (no network, read-only root, no capabilities, uid 10001, the profile's limits, `HOME=/tmp` only) on subpaths of the runs volume. What compose renders for `models.executor: docker` (`docs/deploy.md`). |
| docker | `PEYTO_EXECUTOR=docker`, `PEYTO_RUNS_DIR` (a path on the Docker host) | The same container template, but the worker drives the Docker socket itself with bind mounts. That gives the worker a root-equivalent grant, so it is for tests and for workers that run on the Docker host. |
| ecs | `PEYTO_EXECUTOR=ecs`, `PEYTO_ECS_CLUSTER`, `PEYTO_ECS_SUBNETS`, `PEYTO_ECS_SECURITY_GROUP`, `PEYTO_ECS_EXECUTION_ROLE_ARN`, `PEYTO_ECS_EFS_ID`, `PEYTO_ECS_LOG_GROUP`, `PEYTO_ECS_REGION`, `PEYTO_RUNS_DIR` | One Fargate task per run, from a task definition the worker registers once per image digest: no task role, no secrets, read-only root, no capabilities, uid 10001. Run directories live on EFS behind one access point per image digest (`<runs>/<digest12>/<run_key>`). Rendered for `models.executor: ecs` (`docs/deploy-aws.md`). |

The `launcher`, `docker` and `ecs` executors are container backends: their runs outlive the worker,
which detaches on stop, and the next attempt adopts them. The API and the monitor read
`PEYTO_EXECUTOR_BACKEND` (the workers' executor) to refuse work no worker could place.

**The subprocess executor is not a security boundary.** The child runs under the same user, in the
same container and on the same network as the worker. Anything the worker can read, a plugin can
read too: the worker's environment through `/proc/<pid>/environ` (secrets read from `*_FILE` are
loaded into it), the files under `/run/secrets` (mode 0644 by design), and the database and
MLflow endpoints. Use it for plugins that you wrote or reviewed. For third-party or untrusted
plugins run `PEYTO_EXECUTOR=docker` or `ecs`: the model runs in its own container with no
network, no secrets, a read-only root filesystem, dropped capabilities and only its run directory
mounted.

Run directories live under `PEYTO_RUNS_DIR` (default `<PEYTO_WORKDIR>/runs`). Outputs larger
than `PEYTO_RUN_MAX_OUTPUT_MB` (default 512) are refused. A container placement on a worker whose
executor is `inprocess` or `subprocess` fails the job with "needs model image X; this worker has
no container executor (PEYTO_EXECUTOR)".

## Disk limits

A launch writes only to `out/` of its run directory, which lives on the shared runs volume
(compose: the `peyto-runs` volume; AWS: EFS). What bounds it:

- **Artifact budget.** `read_outcome` walks `out/` before it trusts anything. Files of
  `out/artifact/` count against `PEYTO_RUN_MAX_ARTIFACT_MB` (default 4096) and
  `PEYTO_RUN_MAX_ARTIFACT_FILES` (default 10000); going over fails the run permanently with
  "model output invalid: artifact is too large" (or "too many files"). Forecast and fold files keep
  their own `PEYTO_RUN_MAX_OUTPUT_MB` cap.
- **Entry budget.** The whole of `out/` may hold at most `PEYTO_RUN_MAX_OUTPUT_ENTRIES` files and
  directories (default 20000) nested at most 16 levels deep; the walk stops as soon as one is
  exceeded and the output is invalid.
- **Profile `disk_gib`, ECS.** Sets the task's Fargate ephemeral storage, 21 GiB at least; a
  profile above Fargate's 200 GiB fails the launch with a permanent error.
- **Profile `disk_gib`, Docker.** Not enforced by default. The model container's root filesystem is
  read-only and `/tmp` is a size-limited tmpfs, so the limit would only cover Docker's container
  layer, never `out/`. On a host with overlay2 on XFS mounted with `pquota`, set
  `PEYTO_DOCKER_STORAGE_OPT=on` on the launcher (or on workers that start containers) to pass
  `storage_opt size=<disk_gib>G`; the daemon refuses the container on other storage drivers.
  Without it the executor logs once at start that `disk_gib` is not enforced.

The budget is checked after a launch ends, so a model can still write up to the free space of the
runs volume while it runs. The volume (and EFS, which grows without a hard limit) is bounded only
by the wall-time of the profile and by monitoring it; put the Docker runs volume on its own
filesystem if the host also runs Postgres or object storage.

## Where a model runs

A fit (a train, and the candidate of a backtest) runs in a container only when it needs one:

- its plugin is not installed in the platform image (at a version the spec accepts), or
- the spec pins an image with `model.image`, or
- `model.compute` names a profile with `isolated: true` (a profile with `gpu > 0` is isolated).

Everything else runs in the worker's own environment and the version records no `model_image`.
Built-in plugins, and the seasonal naive benchmark, therefore never pay for a container start
unless a spec asks for it.

A registered version runs where it was trained. With a `model_image` tag it runs in that image;
without one it runs in-process, and a missing plugin fails the run with `PluginNotInstalled`. A
spec can never move an existing version between the two. Online serving runs models in-process
only, and a version follows its recorded image, so a champion with a `model_image` is refused
with "needs model image X; online serving runs in-process (I-23)", shown in `/readyz` and in the
503 body, even when its plugin is also installed in the serve image. Serving versions trained in
an image comes later.

The image is chosen once, when the job is created, and stored in the job payload as `fit_image`.
It is the pinned `model.image`, else the newest active catalog image whose plugin version the
spec accepts. When none exists, or the API's `PEYTO_EXECUTOR_BACKEND` is `inprocess` or
`subprocess`, creating the chain or run is refused with 422. The backtest and the train of one
chain carry the same `fit_image`, and a train only takes as its evidence a backtest whose run
manifest records the same `executor.fit_image` (none for in-process), so the gate compares a
version with a backtest of the same environment.

### The model image catalog

`core.model_images` holds one row per image, pinned by digest (`registry/repo@sha256:...`, with a
registry host, so a bare Docker Hub name is refused). A row carries the plugin's name, version,
capabilities, params JSON schema, retrain strategies, the runner contract it speaks, its Python
version, the conformance result recorded at build time and the image's package list. Workers and
readers can only read it; the API inserts rows and can retire them (`retired_at`). Retired
images stay usable for jobs and versions already placed in them.

A spec whose plugin lives only in the catalog validates against the row: capabilities are
checked as for an installed plugin, and params against the JSON schema, which is weaker than the
plugin's own pydantic model. Custom validators run only inside the runner, at fit time.
`GET /v1/plugins` lists installed plugins and active images (with their `image` and
`conformance`).

## Building a model image

A model image is the runner base image plus one plugin and its pinned dependencies. `peyto-model`
builds it before any training, so the fit can run in it. It is a developer or CI tool, installed
with `uv pip install 'peyto[images]'` in the environment where the plugin is installed, and
workers never build. Images are for Python 3.12 only, like the platform image.

### Registries

Every repository is fully qualified. Its first component is a registry host, which has a dot, a
`host:port` or is `localhost`, so a bare `peyto/models` (which Docker would send to Docker Hub) is
refused by the CLI, the API and the database. Everything stored or launched is
`registry/repo@sha256:digest`.

For development and tests, `docker compose --profile registry up registry` starts a `registry:2`
on `127.0.0.1:5050` (`PEYTO_REGISTRY_PORT` changes the port; MLflow has 5000). Use
`127.0.0.1:5050/peyto/models` as the repository. The integration tests start their own registry
(`tests/integration/registry_fixture.py`) and run only with `PEYTO_TEST_DOCKER_BUILD=1`.

### The base image

`peyto-model base build --repository REG/REPO` is run from a source checkout. It builds the peyto
wheel with `uv build`, builds `deploy/model-base/Dockerfile` from it (Python, uv, peyto without
extras, user 10001, entrypoint `peyto-model-runner`), pushes it as `base-<peyto version>-c<contract
major>` and prints the digest reference, which is what `--base` takes below. The Python and uv
images it starts from are pinned by digest.

### A plugin image

    peyto-model image build --plugin NAME --repository REG/REPO --base REG/BASE@sha256:... \
        --api http://127.0.0.1:8000 --key-file admin.key

The plugin must be installed in the environment that runs the command. The CLI locks the plugin's
dependency closure as installed (the plugin's own distribution and what it requires, pinned,
without peyto), refuses a plugin whose `peyto` requirement excludes the base's version, and
builds a wheel of every distribution that was installed from a local directory. The lock hash
covers the lock lines, the Python version and the base digest, and the tag is
`<plugin>-<version>-<lock hash prefix>`. When the catalog already holds an image of the plugin
with that lock hash, nothing is built. A local plugin whose code changed without a new version
has the same lock hash, so bump its version.

The build then checks the image before it records anything:

1. `uv pip check` runs in the image build, so a lock that breaks a dependency of peyto itself
   fails the build.
2. `describe --plugin NAME` runs in the pushed image and must name the plugin and version.
3. `conformance --plugin NAME` runs there too. A failure stops the build unless
   `--allow-failing-conformance` is given, which records the image with conformance `failed`.
4. A smoke run does a fit and then a predict on `peyto.testing.make_inputs` data through
   `run --dir`, and the outputs are validated like a worker validates them. A plugin that needs
   params or covariates the synthetic data lacks can pass `--smoke-params` (JSON).

Every check runs with `--network none`, a read-only root filesystem, a small `/tmp` tmpfs, no
capabilities and no privilege gain, which is how executors run models. Only then does the CLI
send `POST /v1/model-images` (admin key) with what the image's own `describe` reported and the
packages the fit saw. `peyto-model image list` shows the active images.

The fixture plugin `tests/fixtures/plugins/needs_extra_dep` imports a package the platform image
lacks, and `tests/integration/test_image_build.py` builds an image for it, checks that its
`describe` works without a network and that the platform environment still cannot import the
package.

## Run directory

```
<runs>/<run_key>/in/                       read-only for the model
  request.json                             the request
  history.arrow                            Arrow IPC file, zstd
  future.arrow, static.arrow               optional
  artifact/, artifact_manifest.json        predict and incremental fit
<runs>/<run_key>/launches/<launch_id>/out/ one per launch, never shared
  result.json                              written last, once, atomically
  exit_code                                written just before the runner exits
  artifact/, artifact_manifest.json        fit and incremental fit
  forecast.arrow                           predict
  folds/<fold fingerprint>.arrow           folds, atomic per fold
  runner.log                               capped at 1 MiB, never environment or request values
```

The run key is the first 32 hex characters of `sha256(job id, role, fingerprint)`. The role is
`train`, `candidate`, `champion` or `predict`, so the candidate and the champion of one backtest
never share a key. The fingerprint covers the request (without `run_key`, `reuse` and
`wall_seconds`), the hashes of the input tables, the artifact id, the image and the resource
profile. It does not hash artifact bytes, because a registered version's artifact never changes.

## Request

```json
{
  "contract": "1.0",
  "op": "folds",
  "role": "candidate",
  "run_key": "0f3c...",
  "model_identity": "inproc:ar_recursive==0.3.0",
  "plugin": {"name": "ar_recursive", "version": "0.3.0"},
  "params": {},
  "seed": 7,
  "quantiles": [0.1, 0.5, 0.9],
  "budget": {},
  "inputs": {"origin": "2026-12-08T00:00:00Z", "targets": [], "steps_ahead": [], "tz": "Europe/Paris"},
  "folds": [
    {
      "origin": "2026-12-01T00:00:00Z",
      "targets": ["2026-12-02T00:00:00Z"],
      "steps_ahead": [1],
      "history_start": "2026-10-01T00:00:00Z"
    }
  ],
  "artifact_id": null,
  "reuse": [],
  "wall_seconds": 21600
}
```

`op` is `fit`, `fit_incremental`, `predict` or `folds`. For `folds` the history table holds the
full history once, and each fold sees the rows with `history_start <= ds <= origin`. That slice
rule is the same one the worker uses (`peyto.runner.tables.slice_history`).

A fold's result file is named by its fingerprint: the sha256 of the fold's history slice, the
fold, the model identity, the params, the seed and the quantiles. With `reuse` the runner links
or copies any fold file of an earlier launch whose fingerprint and schema match, and skips that
fold, so a run that was interrupted keeps its finished folds.

## Result

`result.json` carries `contract`, `op`, `role`, `status` (`ok` or `error`), the plugin name and
version, `outputs`, the artifact manifest, the fingerprints of the folds done and reused, the
`environment` (Python, runner and, for a fit, the installed requirements), the elapsed seconds
and, on error, `{category, type, message}` with the message cut to 2000 characters. It is the
source of truth: the exit code only explains a missing result. A write-once guard makes sure the
success path, the wall-time timer and the SIGTERM handler never both write.

The worker trusts nothing it reads back. Forecast tables are checked against the requested
quantiles (`ForecastOutput`), a fold run must return exactly the folds it was given, the
artifact files must exist inside the artifact directory, and symlinks in `out/` are refused.

## Exit codes

| Code | Meaning | What the worker does |
|---|---|---|
| 0 | ok | Reads and validates the outputs. |
| 2 | bad request or unsupported contract major | Fails the job with "runner contract mismatch". |
| 3 | plugin missing, or a different version | Fails the job and names the plugin. |
| 4 | input rejected (`ValueError`, `LeakageError`, `InsufficientHistoryError`) | Fails the job with the message. |
| 5 | the model raised | Fails the job with `Type: message`. |
| 6 | the output breaks the contract | Fails the job with "model output invalid". |
| 7 | the runner's wall time ran out | Fails the job with "timed out after N s". |
| 137 | killed, usually out of memory | Fails the job with "killed: out of memory". |
| 143 | terminated without a result | Treated as transient: the job is deferred with a backoff. |

The runner writes its result and then exits on SIGTERM (code 143) and when `wall_seconds` passes
(code 7). The executor kills a run at `wall_seconds + 60` seconds after it started.

## Commands

- `peyto-model-runner run --dir D --launch ID` runs the request in `D/in`.
- `peyto-model-runner describe [--plugin NAME]` prints the plugin's name, version, capabilities,
  params schema and retrain strategies as JSON. Without `--plugin` it picks the only installed
  plugin that is not built in, and exits with code 2 when that is ambiguous.
- `peyto-model-runner conformance [--plugin NAME]` prints the conformance report as JSON and
  exits with code 5 when a check fails.

## Writing a plugin for the runner

Nothing changes for a plugin. `fit`, `predict`, `save` and `load` behave as before, and
`fit_incremental` stays optional. A plugin must not read the network or the environment for
anything but its own configuration, because a model run gets neither the worker's connection
strings nor its secrets.
