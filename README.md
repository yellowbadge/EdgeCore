# EdgeCore

An open-source, ML-first decision engine for weekly rebalancing of Indian
cash equities. No chatbot, LLM, stock-tip feed, or live order routing in
v0.1. **This is a research proposal and research infrastructure, not an
approved implementation or a claim of outperformance.**

EdgeCore tests a specific thesis: with identical forecasts and constraints,
an uncertainty-aware no-trade hurdle improves net risk-adjusted returns
versus simpler rebalancing. The benchmark is built alongside the algorithm
so the claim is falsifiable — code, protocol, baselines and limitations are
published; comparative performance claims are published only when the
evidence supports the exact scope of the claim.

See [`EdgeCore | Product and Engineering Blueprint v0.1.pdf`](../../Desktop)
on the author's Desktop for the full PRD / TRD / app flow / UI brief /
backend schema / implementation plan, and [`DECISIONS.md`](DECISIONS.md) for
open founder decisions that gate later milestones.

## Status

Weeks 1-6 complete this closes out the blueprint's original v0.1
implementation plan (contracts and fixtures; simulator and baselines; ML
and decision policy; benchmark and reporting; research UI and paper
ledger; pilot-ready CLI release). Weeks 7-10, beyond the original plan,
add the champion-policy run loop, benchmark-run persistence,
property-based invariant tests, and CLI wiring for the run loop that
Week 6/7 flagged as missing.

Week 11 wires `edgecore fixtures build`/`fixtures validate` into the
`dataset_snapshot`/`dataset_asset`/`validation_issue` tables they'd
previously left untouched: `fixtures build --persist-db --workspace-id`
writes the `dataset_snapshot` (status `pending`) and its `dataset_asset`
rows from the manifest just written to disk; `fixtures validate
--persist-db --snapshot-id` then runs the existing no-future-data check
and records the outcome -- `passed`, or `failed` with one `validation_issue`
row per violating (instrument, session) pair (the violating instrument id
goes in `detail_json` rather than the FK column, since nothing in this
codebase populates the `instrument` table for synthetic fixtures yet).
This closes the last piece of **Quickstart** that required inserting a
`dataset_snapshot` row by hand; a `workspace` row still does (see below).

Week 10 exposes the Week 7 run loop through the CLI: `edgecore paper
propose-decision --policy {A_momentum,B_topk_lgbm,C_fixed_rebalance,
D_fixed_hurdle,E_adaptive_hurdle}` builds the named policy (mirroring
the benchmark runner's own arm names, so a champion role from a
`bench run --persist-db` comparison can be re-created here by the same
name) and commits one paper session's orders; `edgecore paper
settle-decision` resolves them against execution-session prices and
reconciles the session. See `src/edgecore/paper/policy_factory.py` for
the name -> `PolicyFn` dispatch. The full pipeline -- benchmark, persist,
paper book, run loop -- is now drivable entirely from the CLI; see
**Quickstart**.

Week 9 fills in `tests/property` (scaffolded with `hypothesis` since
Week 1, but empty until now): `test_ledger_invariants.py` checks that
the backtest ledger's cash never goes negative and positions never go
short under a wide random space of prices and policy weights, including
adversarial weights outside `[0, 1]`; `test_point_in_time.py` checks
that a policy's `DecisionContext.price_lookup` never contains a bar
whose `known_at` lands after that decision's cutoff, across a wide
random space of late-arriving-data delay patterns. Both check invariants
the engine is supposed to hold unconditionally, not specific scenarios.

Week 8 wires `edgecore bench run` into the `run` lifecycle it previously
only read from: pass `--persist-db --workspace-id --snapshot-id --title`
and it writes one `experiment`/`experiment_spec`, one `run` per arm,
`metric` rows for each arm's holdout-window numbers, one shared text-report
`artifact`, and one `comparison` tying every arm together --
`src/edgecore/reports/persistence.py`. This is what gives `paper
create-book --champion-run-id` a real, freshly computed run id to point
at, instead of one inserted by hand. See DECISIONS.md for the two
scope notes (no fabricated stage-by-stage `run_event` history; `attempt_no`
distinguishes arms under one spec rather than tracking retries).

Week 7 adds the champion-policy run loop (`edgecore.paper.run_loop`):
`propose_decision` calls a frozen policy at a weekly decision cutoff
using the paper book's live cash/positions (reusing `simulate.engine`'s
exact `DecisionContext` and target-share sizing) and commits the
resulting orders; `settle_decision` resolves every proposed order
against execution-session open prices -- filling the affordable/available
quantity even when it's less than requested (mirroring `run_backtest`'s
behaviour exactly, so a paper book's performance stays comparable to the
backtest that selected this policy as champion), or marking an order
`unfilled` with a reason code (`missing_open`, `cash_capped`,
`insufficient_shares`) when nothing can execute at all -- then reconciles
the session. Nothing yet schedules this loop automatically (a cron job,
say); these are the two functions such a scheduler would call once per
decision cycle.

Week 6 wired the whole pipeline into the CLI end to end: `edgecore
fixtures build` -> `edgecore db migrate` -> `edgecore bench run` (runs
the full A-E comparable-arm benchmark against a fixture bundle and
writes the headless text report) -> `edgecore paper create-book` /
`show-book` (opens and inspects a paper-trading ledger). See
**Quickstart** below. "Pilot-ready" here means *engineering*-ready, not
pilot-*approved*: every item under "Before pilot" in `DECISIONS.md`
(license, data source, metric guardrails, test cutoffs, reference
hardware) is still an open founder decision, not resolved by this release.

Week 5 added the persistent paper-trading ledger (`edgecore.paper`) over
the SQLite `paper_book` / `paper_session` / `paper_order` / `paper_fill`
/ `ledger_entry` tables, with a `draft` -> `decision_committed` ->
`awaiting_execution_data` -> `reconciled`/`blocked` state machine for
forward observation of a frozen champion policy -- any order left
`proposed` with no fill (and no explicit `unfilled`/`blocked`
resolution) blocks reconciliation rather than reconciling with a silent
gap in the ledger -- and a read-only research API (`edgecore.api`,
FastAPI) exposing paper books and sessions.
Run F (a stronger Qlib model) remains explicitly out of scope. Nothing
here executes real trades or talks to a broker; there is no such
capability in scope for v0.1.

## Quickstart

```bash
# 1. Generate the deterministic synthetic fixture bundle.
uv run edgecore fixtures build --out fixtures/generated
uv run edgecore fixtures validate --dir fixtures/generated

# 2. Create and migrate a workspace database, with a workspace row
#    (fixtures build doesn't create the workspace itself -- only the
#    dataset_snapshot/dataset_asset rows below).
uv run edgecore db migrate --path workspace.sqlite3
# ... insert into workspace by hand, or via a script ...

# 2b. Persist this fixture bundle's dataset_snapshot, then validate it
#     (both write into workspace.sqlite3; use the printed snapshot id below).
uv run edgecore fixtures build --out fixtures/generated \
    --persist-db workspace.sqlite3 --workspace-id ws-1
uv run edgecore fixtures validate --dir fixtures/generated \
    --persist-db workspace.sqlite3 --snapshot-id <snapshot id from above>

# 3. Run the full A-E comparable-arm benchmark, write the text report, and
#    persist it (experiment/run/metric/artifact/comparison rows).
uv run edgecore bench run --fixtures fixtures/generated --out report.txt \
    --persist-db workspace.sqlite3 --workspace-id ws-1 \
    --snapshot-id <snapshot id from step 2b> --title "benchmark run"
# (prints each arm's run id -- use E_adaptive_hurdle's as --champion-run-id below)

# 4. Open a paper book observing the champion run.
uv run edgecore paper create-book --path workspace.sqlite3 \
    --workspace-id ws-1 --champion-run-id <E_adaptive_hurdle run id> \
    --starting-cash-paise 10000000

# 5. Drive one decision cycle: propose at a weekly decision cutoff, then
#    settle against the next session's open prices.
uv run edgecore paper propose-decision --path workspace.sqlite3 \
    --book-id <id from step 4> --fixtures fixtures/generated \
    --decision-session 2024-01-05 --policy E_adaptive_hurdle \
    --decision-snapshot-id <snapshot id from step 2b> \
    --manifest-sha256 <manifest_sha256 from step 1>
uv run edgecore paper settle-decision --path workspace.sqlite3 \
    --book-id <id from step 4> --session-id <id from propose-decision> \
    --fixtures fixtures/generated --execution-session 2024-01-08 \
    --settlement-snapshot-id <snapshot id from step 2b>
uv run edgecore paper show-book --path workspace.sqlite3 --book-id <id from step 4>
```

## Development

```bash
uv sync --dev
uv run pytest
```

Requires Python 3.12 (see `.python-version`), [uv](https://docs.astral.sh/uv/),
and (for LightGBM) `libomp` (`brew install libomp` on macOS).

**macOS dev note:** in this environment, `uv run` sometimes silently loses
the `edgecore` editable install (`ModuleNotFoundError: No module named
'edgecore'`) because macOS's `hidden` file flag (`chflags hidden`) gets set
on the editable-install `.pth` file in `.venv`, and Python's `site.py`
explicitly skips hidden `.pth` files. If this happens, either run
`chflags nohidden .venv/lib/python3.12/site-packages/_editable_impl_edgecore.pth`
or prefix commands with `PYTHONPATH=src` (e.g. `PYTHONPATH=src uv run pytest`),
which bypasses the `.pth` mechanism entirely.
