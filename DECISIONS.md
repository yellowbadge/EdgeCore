# Open decisions (from blueprint §06 "Decisions before coding or pilot")

These need a founder call before the matching gate is reached. Tracked here so
they don't get silently defaulted inside code.

## Before pilot
- [ ] v0.1 audience and scope — confirm as scoped in PRD (Python-capable
      independent systematic traders; no beginner/discretionary/HFT support)
- [ ] Primary metric and guardrails — draft in blueprint: net Sharpe
      improvement (E vs D), max drawdown no more than 2pp worse, one-way
      turnover no higher. **Needs sign-off before BENCH-01.**
- [ ] Project license — Apache-2.0 proposed in blueprint; pending dependency
      review (CVXPY solver licensing, LightGBM, etc.) before it's final.
      `pyproject.toml` currently declares `Apache-2.0` provisionally.
- [ ] Data license — retention and redistribution rights; first dataset
      provider. Blocks real (non-synthetic) data ingestion.
- [ ] Test cutoffs and evaluation minimums for the benchmark protocol.
- [ ] Reference hardware and acceptable stress-cost scenarios.

## Only later (not required to begin local research build)
- [ ] Hosting strategy
- [ ] Paid monitoring
- [ ] Benchmark leaderboard
- [ ] Broker integration
- [ ] Regulatory assessment for public ticker-level signals or live execution

## Default constants awaiting review
These are implemented with explicit, clearly-tagged defaults so nothing is
silently assumed — see `src/edgecore/policy/constants.py` and
`src/edgecore/policy/hurdle.py`.
- Cash floor: 5%
- Single-name cap: 10%
- Sector cap: 25%
- Max order size: 5% of trailing ADV
- Hurdle warm-up: fixed floor 0.0025 (adaptive hurdle requires ≥20 matured
  out-of-sample forecast-error observations before it activates)
- Adaptive hurdle: `fixed_floor + clip(1.5 × trailing_oos_error, 0.001, 0.01)`
  — multiplier and clip bounds chosen in development (2026-12-10), not yet
  validated against the benchmark gate (BENCH-01).
- Forecast utility risk aversion: `U = q50 - 0.5 × (q90 - q50)` — only the
  upside spread is penalized; chosen in development (2026-12-10).
- Paired block bootstrap protocol (frozen before any holdout run, per the
  blueprint's benchmark contract): block length 5 sessions (matches the
  forecast horizon), 10,000 resamples — chosen in development (2026-12-10),
  see `src/edgecore/reports/bootstrap.py`.
- Paper-trading settlement, partial-fill policy: a proposed order that is
  only partially affordable/available at settlement is filled for whatever
  quantity is affordable/available, mirroring `run_backtest`'s behaviour
  exactly rather than treating any shortfall as `blocked` for review —
  chosen in development (2026-12-10), see
  `src/edgecore/paper/run_loop.py::_resolve_order_outcome`. Rationale: a
  paper book exists to observe the champion policy under the *same*
  execution rules as the backtest that selected it, not a stricter one.

## Deferred: benchmark Run F
Blueprint Run F ("a stronger Qlib model, e.g. HIST, if it can be adapted to
identical inputs without advantaging a side") is not built. This project only
ships synthetic fixtures (no real point-in-time Indian-equities data yet), so
there is no dataset on which a Qlib integration could have genuine input
parity with Runs A-E. Revisit once a real licensed data source is wired in
(see "First dataset provider" under founder approvals above).

## Resolved (Week 8): experiment/run/artifact/metric persistence
`edgecore bench run` can now persist its results: pass `--persist-db
--workspace-id --snapshot-id --title` and it writes one `experiment` /
`experiment_spec`, one `run` per arm, `metric` rows (net Sharpe, one-way
turnover, max drawdown, cost drag) for each arm's holdout window, one
shared `artifact` row for the text report (attached to the
`E_adaptive_hurdle` run, the primary-comparison arm), and one
`comparison` + `comparison_member` tying every arm's run together. See
`src/edgecore/reports/persistence.py::persist_benchmark_run`. This is
what finally gives `paper create-book --champion-run-id` a real, freshly
computed `run.id` to point at, instead of one inserted by hand.

Two scope notes worth knowing, not open decisions:
- `run.status`/`run_event` go straight to `succeeded` with a single event
  (`computed_by_benchmark_runner`), not a real `queued -> validating ->
  training -> simulating -> reporting` timeline -- `run_benchmark` computes
  every arm synchronously in one CLI invocation, so there is no staged
  history to recover; fabricating one would be dishonest, not more precise.
- `run.attempt_no` is reused to distinguish each arm's run under one
  shared `spec_id` (to satisfy the schema's `(spec_id, attempt_no)`
  uniqueness), not to represent a retry of the same arm -- no arm here is
  ever retried.
## Resolved (Week 11): dataset_snapshot/dataset_asset/validation_issue persistence
`edgecore fixtures build --persist-db --workspace-id` now writes the
`dataset_snapshot` (status `pending`) and one `dataset_asset` row per
manifest asset; `edgecore fixtures validate --persist-db --snapshot-id`
then runs the existing no-future-data check and records the outcome --
`passed`, or `failed` with one `validation_issue` row per violating
(instrument, session) pair. See
`src/edgecore/data/snapshot_persistence.py`.

Decision made in development (2026-12-11), confirming the founder's
guidance from the Learn-by-Doing request: one `validation_issue` row per
violation, not one aggregate row with a count/sample -- a downstream
consumer (a future run that wants to exclude just the bad instrument/
session pairs rather than discard the whole snapshot) needs the
per-violation detail, which an aggregate row can't support.

One scope note worth knowing, not an open decision: `validation_issue
.instrument_id` is a real foreign key to `instrument(id)`, but nothing
in this codebase populates the `instrument` table yet for synthetic
fixtures (`PRAGMA foreign_keys = ON` on every connection, confirmed by
reading `src/edgecore/db/connection.py`). Writing the synthetic
instrument id there would violate the FK the first time a validation
actually failed. The violating instrument id goes in `detail_json`
instead; `instrument_id` is left `NULL` until a real instrument-table
provider exists (see "First dataset provider" above).

This closes the last piece of the **Quickstart** pipeline that required
inserting a row by hand -- a `workspace` row still does, since nothing
in this codebase creates workspaces.

## Resolved (Week 10): CLI wiring for the champion-policy run loop
`edgecore paper propose-decision` / `edgecore paper settle-decision` now
expose the Week 7 run loop (`edgecore.paper.run_loop`) from the CLI, the
one piece still only callable from Python after Week 7. `--policy` names
one of the benchmark runner's own arm names (`A_momentum` ..
`E_adaptive_hurdle`, see `src/edgecore/paper/policy_factory.py`), so a
champion role recorded by `bench run --persist-db`'s `comparison_member`
can be re-created here by copying that same string, rather than hand-
wiring a `PolicyFn` in Python. The full pipeline -- benchmark, persist,
paper book, propose, settle -- is now drivable end to end from the CLI.

## Release readiness vs. pilot readiness (Week 6)
Week 6 ("pilot-ready release") closed the engineering gaps that made the
system usable end-to-end from the CLI alone (`fixtures build` -> `db
migrate` -> `bench run` -> `paper create-book`/`show-book`). It did **not**
resolve any item under "Before pilot" above (license, data source, metric
guardrails, test cutoffs, reference hardware) — those remain founder
decisions, not engineering work, and a real pilot cannot start without
them.
