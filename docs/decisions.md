# Decisions

Deviations from, and decisions on top of, `docs/forecast_platform_v0.html`.

| Date | Decision | Why |
|---|---|---|
| 2026-12-05 | Python 3.12 for the platform image | Widest wheel support across Feast, MLflow, statsforecast and LightGBM. |
| 2026-12-05 | Package is `peyto`; doc paths `forecast.*` read as `peyto.*` (`peyto.api.main`, `peyto-worker`, `peyto-monitor`); entry-point groups `peyto.models` and `peyto.grids` | Project name. |
| 2026-12-05 | Time is user-defined per spec: a TimeGrid of periods, a `data_lag`, and run rules (`on: period` or `cron`). Origins and targets are period starts (`timestamptz`). See the roadmap's "time model" and design-doc chunk D. | Cadence can be every 10 minutes, daily, market days, market-hour bars, or custom (grid plugins). |
| 2026-12-05 | `ForecastInputs` drops `freq`; it carries `targets` (period starts) and `steps_ahead` (h per target). | Holidays and sessions make a frequency string insufficient; the grid decides the targets. |
| 2026-12-05 | `horizon: {steps, gap}` - forecast gap; lags and seasonality are grid periods or wall-clock durations `{every: 1d}` resolved through the grid. | Forecast lag and "same time yesterday" lags on any grid. |
| 2026-12-05 | Quantile columns are `q10`, `q50`, `q90` (whole percents). | Match the `forecast.forecasts` table. |
| 2026-12-05 | Publishing uniqueness via a `(spec, origin)` ledger; storage LIST(spec) then RANGE(origin). Replaces one LIST partition per origin. | 10-minute cadence would create ~52k partitions per spec per year. |
| 2026-12-06 | Compute placement belongs in the model deployment config (per spec): same machine or remote VMs (e.g. AWS EC2) per model. **Deferred past v0** — v0 runs local Docker workers only. Future: a `compute`/executor block on the spec, implemented behind the design doc's deferred Executor port over the job table. | Different models can need different machines (CPU vs GPU, size, region) without conflicting. v0 stays focused; the queue-as-source-of-truth design keeps remote executors a cheap later addition. |
| 2026-12-06 | Recursion runs in memory inside the plugin via `RecursiveForecaster` (`peyto.plugins.recursive`). The history window covers the resolved max lag plus window and does not grow with H: each step's prediction extends the history in memory and never goes back to the feature store. Future-covariate frames are keyed `(series_id, h)` and must cover steps `1..gap+H` (`check_future_coverage`). The gap is rolled through, not published (time-model rule 9); the `gap_consistency` conformance check enforces for every plugin that a gap forecast equals the tail of the no-gap forecast. | One feature-store read per forecast and a single place for roll-through logic; gap handling cannot silently diverge between plugins. |
