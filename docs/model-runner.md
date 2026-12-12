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
| subprocess | `PEYTO_EXECUTOR=subprocess` | Runs `peyto-model-runner` in a child process through the run directory. The child gets only `PATH`, `HOME=/tmp` and `PYTHONUNBUFFERED`, never the worker's connection strings. |

Run directories live under `PEYTO_RUNS_DIR` (default `<PEYTO_WORKDIR>/runs`). Outputs larger
than `PEYTO_RUN_MAX_OUTPUT_MB` (default 512) are refused.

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
