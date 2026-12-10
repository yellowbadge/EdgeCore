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
ledger; pilot-ready CLI release). Week 7, beyond the original plan, adds
the champion-policy run loop (`edgecore.paper.run_loop`) that was
flagged as missing at the end of Week 6: `propose_decision` calls a
frozen policy at a weekly decision cutoff using the paper book's live
cash/positions (reusing `simulate.engine`'s exact `DecisionContext` and
target-share sizing) and commits the resulting orders; `settle_decision`
resolves every proposed order against execution-session open prices --
filling the affordable/available quantity even when it's less than
requested (mirroring `run_backtest`'s behaviour exactly, so a paper
book's performance stays comparable to the backtest that selected this
policy as champion), or marking an order `unfilled` with a reason code
(`missing_open`, `cash_capped`, `insufficient_shares`) when nothing can
execute at all -- then reconciles the session. Nothing yet schedules
this loop automatically (a cron job, say); these are the two functions
such a scheduler would call once per decision cycle. See DECISIONS.md.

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
FastAPI) exposing paper books and sessions. `bench run` still does not
persist into the `run`/`artifact`/`metric` tables -- see DECISIONS.md.
Run F (a stronger Qlib model) remains explicitly out of scope. Nothing
here executes real trades or talks to a broker; there is no such
capability in scope for v0.1.

## Quickstart

```bash
# 1. Generate the deterministic synthetic fixture bundle.
uv run edgecore fixtures build --out fixtures/generated
uv run edgecore fixtures validate --dir fixtures/generated

# 2. Create and migrate a workspace database.
uv run edgecore db migrate --path workspace.sqlite3

# 3. Run the full A-E comparable-arm benchmark and write the text report.
uv run edgecore bench run --fixtures fixtures/generated --out report.txt

# 4. (Needs a real `run` row inserted first -- see DECISIONS.md "Deferred:
#    experiment/run/artifact persistence".) Open and inspect a paper book.
uv run edgecore paper create-book --path workspace.sqlite3 \
    --workspace-id ws-1 --champion-run-id run-1 --starting-cash-paise 10000000
uv run edgecore paper show-book --path workspace.sqlite3 --book-id <id from above>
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
