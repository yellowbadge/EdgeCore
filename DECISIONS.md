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

## Deferred: experiment/run/artifact persistence
`edgecore bench run` (CLI, Week 6) computes a `BenchmarkReport` straight
from a fixture bundle and writes a text report to a file; it does not write
`experiment` / `experiment_spec` / `run` / `artifact` / `metric` rows into
the workspace SQLite database, even though those tables exist (migration
0001) and `src/edgecore/paper` already requires a real `run.id` as a
foreign key for a paper book's `champion_run_id`. Today that id must be
inserted by hand (or by a test fixture) before `paper create-book` will
work. Wiring the benchmark/training pipeline into the `run` lifecycle
(queued -> validating -> training -> simulating -> reporting -> succeeded)
is real, non-trivial scope on its own and is left for a later pass rather
than bolted on here.

## Release readiness vs. pilot readiness (Week 6)
Week 6 ("pilot-ready release") closed the engineering gaps that made the
system usable end-to-end from the CLI alone (`fixtures build` -> `db
migrate` -> `bench run` -> `paper create-book`/`show-book`). It did **not**
resolve any item under "Before pilot" above (license, data source, metric
guardrails, test cutoffs, reference hardware) — those remain founder
decisions, not engineering work, and a real pilot cannot start without
them.
