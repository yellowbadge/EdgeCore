"""EdgeCore CLI. Blueprint §02: "The CLI and API call the same Python domain
services" — these commands are thin wrappers over edgecore.db and
edgecore.data, not a separate code path.
"""

from __future__ import annotations

from pathlib import Path

import typer

from edgecore.data.fixtures import generate_synthetic_bundle, write_bundle
from edgecore.data.manifest import build_manifest
from edgecore.data.snapshot_persistence import persist_dataset_snapshot, record_validation_result
from edgecore.data.time_contract import POST_CLOSE_CUTOFF_TIME
from edgecore.db.connection import connect
from edgecore.db.migrate import current_version, migrate
from edgecore.paper.book import PaperLedgerError, cash_paise, create_book, get_book, positions
from edgecore.paper.policy_factory import POLICY_NAMES, build_named_policy
from edgecore.paper.run_loop import propose_decision, settle_decision
from edgecore.paper.session import list_orders
from edgecore.reports.benchmark import DEFAULT_TOP_K, run_benchmark
from edgecore.reports.persistence import persist_benchmark_run
from edgecore.reports.render import render_text_report
from edgecore.simulate.engine import build_price_lookup

app = typer.Typer(
    no_args_is_help=True,
    help="EdgeCore research-engine CLI (local-first, no live trading).",
)
db_app = typer.Typer(no_args_is_help=True, help="Workspace database commands.")
fixtures_app = typer.Typer(no_args_is_help=True, help="Synthetic fixture commands.")
bench_app = typer.Typer(no_args_is_help=True, help="Comparable-arm benchmark commands.")
paper_app = typer.Typer(no_args_is_help=True, help="Paper-trading ledger commands.")
app.add_typer(db_app, name="db")
app.add_typer(fixtures_app, name="fixtures")
app.add_typer(bench_app, name="bench")
app.add_typer(paper_app, name="paper")


@db_app.command("migrate")
def db_migrate(
    path: Path = typer.Option(..., "--path", help="SQLite workspace database file."),
) -> None:
    """Apply all pending numbered migrations to a workspace database."""
    conn = connect(path)
    applied = migrate(conn)
    if applied:
        typer.echo(f"Applied migrations: {applied} (now at version {current_version(conn)})")
    else:
        typer.echo(f"Already at version {current_version(conn)}; nothing to apply.")
    conn.close()


@fixtures_app.command("build")
def fixtures_build(
    out: Path = typer.Option(..., "--out", help="Directory to write bars/actions parquet into."),
    seed: int = typer.Option(20260101, "--seed", help="Deterministic RNG seed."),
    n_instruments: int = typer.Option(12, "--n-instruments"),
    persist_db: Path | None = typer.Option(
        None,
        "--persist-db",
        help="Workspace database to persist this snapshot's dataset_snapshot/"
        "dataset_asset rows into (requires --workspace-id; the snapshot's "
        "validation_status starts 'pending' until `fixtures validate --persist-db`).",
    ),
    workspace_id: str | None = typer.Option(None, "--workspace-id"),
) -> None:
    """Generate the deterministic synthetic bundle (splits/holidays/delayed/missing-open)."""
    import datetime

    bundle = generate_synthetic_bundle(seed=seed, n_instruments=n_instruments)
    paths = write_bundle(bundle, out)
    manifest = build_manifest(
        assets_root=out,
        asset_paths=paths,
        source="synthetic",
        license_ref="internal-synthetic",
        allow_export=True,
        valid_from=str(bundle.sessions[0]),
        valid_to=str(bundle.sessions[-1]),
        cutoff_policy="post_close_17:30_utc",
        schema_version="bars-v1,actions-v1",
        row_counts={"bars": bundle.bars.height, "actions": bundle.actions.height},
    )
    manifest_path = out / "manifest.json"
    manifest_path.write_text(manifest.to_json())
    typer.echo(f"Wrote {paths['bars']} ({bundle.bars.height} rows)")
    typer.echo(f"Wrote {paths['actions']} ({bundle.actions.height} rows)")
    typer.echo(f"manifest_sha256={manifest.manifest_sha256()}")

    if persist_db is not None:
        if workspace_id is None:
            typer.echo("error: --persist-db requires --workspace-id", err=True)
            raise typer.Exit(code=1)
        conn = connect(persist_db)
        snapshot_id = persist_dataset_snapshot(
            conn,
            workspace_id=workspace_id,
            manifest=manifest,
            created_at=datetime.datetime.now(datetime.UTC).isoformat(),
        )
        conn.close()
        typer.echo(f"Persisted dataset_snapshot {snapshot_id} (status: pending)")


@fixtures_app.command("validate")
def fixtures_validate(
    directory: Path = typer.Option(..., "--dir", help="Directory containing bars.parquet."),
    persist_db: Path | None = typer.Option(
        None, "--persist-db", help="Workspace database holding the snapshot to update."
    ),
    snapshot_id: str | None = typer.Option(
        None, "--snapshot-id", help="id of the dataset_snapshot row to mark passed/failed."
    ),
) -> None:
    """Check the no-future-data invariant: known_at must never precede its own session."""
    import polars as pl

    bars = pl.read_parquet(directory / "bars.parquet")
    violations = bars.filter(pl.col("known_at").dt.date() < pl.col("session"))

    if persist_db is not None:
        if snapshot_id is None:
            typer.echo("error: --persist-db requires --snapshot-id", err=True)
            raise typer.Exit(code=1)
        conn = connect(persist_db)
        status = record_validation_result(conn, snapshot_id=snapshot_id, violations=violations)
        conn.close()
        typer.echo(f"Recorded validation_status={status} for snapshot {snapshot_id}")

    if violations.height:
        typer.echo(f"FAIL: {violations.height} row(s) known before their own session.", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"OK: {bars.height} rows, no future-data violations.")


@bench_app.command("run")
def bench_run(
    fixtures_dir: Path = typer.Option(
        ..., "--fixtures", help="Directory containing bars.parquet (from `fixtures build`)."
    ),
    out: Path = typer.Option(..., "--out", help="File to write the headless text report to."),
    starting_cash_paise: int = typer.Option(
        100_000_00, "--starting-cash-paise", help="Starting cash for every arm, in paise."
    ),
    top_k: int = typer.Option(DEFAULT_TOP_K, "--top-k"),
    train_frac: float = typer.Option(0.5, "--train-frac"),
    tune_frac: float = typer.Option(0.25, "--tune-frac"),
    stressed_costs: bool = typer.Option(
        False, "--stressed-costs", help="Use the stressed cost profile for every arm."
    ),
    persist_db: Path | None = typer.Option(
        None,
        "--persist-db",
        help="Workspace database to persist this run's experiment/run/metric/"
        "artifact/comparison rows into (requires --workspace-id, --snapshot-id, "
        "--title). Omit to only write the text report, as before.",
    ),
    workspace_id: str | None = typer.Option(None, "--workspace-id"),
    snapshot_id: str | None = typer.Option(
        None, "--snapshot-id", help="id of an existing `dataset_snapshot` row."
    ),
    title: str | None = typer.Option(None, "--title", help="Title for the `experiment` row."),
) -> None:
    """Run the full A-E comparable-arm benchmark against a fixture bundle and
    write the headless text report (blueprint §06 Week 4)."""
    import datetime

    import polars as pl

    bars = pl.read_parquet(fixtures_dir / "bars.parquet")
    sessions = sorted(bars["session"].unique().to_list())
    universe = sorted(bars["instrument_id"].unique().to_list())

    report = run_benchmark(
        bars=bars,
        sessions=sessions,
        universe=universe,
        starting_cash_paise=starting_cash_paise,
        top_k=top_k,
        train_frac=train_frac,
        tune_frac=tune_frac,
        stressed_costs=stressed_costs,
    )
    text = render_text_report(report)
    out.write_text(text)
    typer.echo(text)
    typer.echo(f"\nWrote report to {out}")

    if persist_db is not None:
        if workspace_id is None or snapshot_id is None or title is None:
            typer.echo(
                "error: --persist-db requires --workspace-id, --snapshot-id and --title",
                err=True,
            )
            raise typer.Exit(code=1)
        conn = connect(persist_db)
        result = persist_benchmark_run(
            conn,
            workspace_id=workspace_id,
            title=title,
            snapshot_id=snapshot_id,
            config={
                "starting_cash_paise": starting_cash_paise,
                "top_k": top_k,
                "train_frac": train_frac,
                "tune_frac": tune_frac,
                "stressed_costs": stressed_costs,
            },
            report=report,
            report_path=out,
            code_revision=_git_revision(),
            environment_sha256=_environment_sha256(),
            now=datetime.datetime.now(datetime.UTC).isoformat(),
        )
        conn.close()
        typer.echo(f"\nPersisted comparison {result['comparison_id']} to {persist_db}")
        for arm_name, run_id in result.items():
            if arm_name != "comparison_id":
                typer.echo(f"  run {run_id}: {arm_name}")


def _git_revision() -> str:
    """Best-effort `run.code_revision` -- a research tool's provenance tag,
    not a strict reproducibility guarantee; falls back to "unknown" outside
    a git checkout."""
    import subprocess

    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, check=True, text=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _environment_sha256() -> str:
    """Best-effort `run.environment_sha256` -- hashes the lockfile that
    pins every dependency's exact version, if present."""
    from edgecore.data.manifest import sha256_file

    lockfile = Path(__file__).resolve().parents[3] / "uv.lock"
    return sha256_file(lockfile) if lockfile.exists() else "unknown"


@paper_app.command("create-book")
def paper_create_book(
    path: Path = typer.Option(..., "--path", help="SQLite workspace database file."),
    workspace_id: str = typer.Option(..., "--workspace-id"),
    champion_run_id: str = typer.Option(
        ..., "--champion-run-id", help="id of an existing `run` row to observe."
    ),
    starting_cash_paise: int = typer.Option(..., "--starting-cash-paise"),
) -> None:
    """Open a new paper book for forward observation of a frozen champion
    policy (blueprint §03 "Paper", Week 5)."""
    import datetime

    conn = connect(path)
    book_id = create_book(
        conn,
        workspace_id=workspace_id,
        champion_run_id=champion_run_id,
        starting_cash_paise=starting_cash_paise,
        created_at=datetime.datetime.now(datetime.UTC).isoformat(),
    )
    conn.close()
    typer.echo(f"Created paper book {book_id}")


@paper_app.command("show-book")
def paper_show_book(
    path: Path = typer.Option(..., "--path", help="SQLite workspace database file."),
    book_id: str = typer.Option(..., "--book-id"),
) -> None:
    """Print a paper book's status, cash and positions (projected from its
    append-only ledger entries)."""
    conn = connect(path)
    try:
        book = get_book(conn, book_id)
    except PaperLedgerError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"book {book.id} ({book.status}), champion run {book.champion_run_id}")
    typer.echo(f"cash: {cash_paise(conn, book_id)} paise")
    typer.echo(f"positions: {positions(conn, book_id)}")
    conn.close()


@paper_app.command("propose-decision")
def paper_propose_decision(
    path: Path = typer.Option(..., "--path", help="SQLite workspace database file."),
    book_id: str = typer.Option(..., "--book-id"),
    fixtures_dir: Path = typer.Option(
        ..., "--fixtures", help="Directory containing bars.parquet."
    ),
    decision_session: str = typer.Option(
        ..., "--decision-session", help="ISO date (YYYY-MM-DD) of the weekly decision cutoff."
    ),
    policy: str = typer.Option(
        ..., "--policy", help=f"One of: {', '.join(POLICY_NAMES)}."
    ),
    decision_snapshot_id: str = typer.Option(
        ..., "--decision-snapshot-id", help="id of the dataset_snapshot known at this cutoff."
    ),
    manifest_sha256: str = typer.Option(..., "--manifest-sha256"),
    top_k: int = typer.Option(DEFAULT_TOP_K, "--top-k"),
) -> None:
    """Call the frozen champion policy at one weekly decision cutoff and
    commit the resulting orders to a new paper session (Week 10)."""
    import datetime

    import polars as pl

    bars = pl.read_parquet(fixtures_dir / "bars.parquet")
    sessions = sorted(bars["session"].unique().to_list())
    universe = sorted(bars["instrument_id"].unique().to_list())
    price_lookup = build_price_lookup(bars)

    decision_date = datetime.date.fromisoformat(decision_session)
    if decision_date not in sessions or sessions.index(decision_date) + 1 >= len(sessions):
        typer.echo(
            f"error: {decision_session} is not a session with a following "
            "execution session in this fixture bundle",
            err=True,
        )
        raise typer.Exit(code=1)
    execution_session = sessions[sessions.index(decision_date) + 1]
    cutoff_at = datetime.datetime.combine(decision_date, POST_CLOSE_CUTOFF_TIME)

    policy_fn = build_named_policy(
        policy, bars=bars, sessions=sessions, universe=universe, top_k=top_k
    )

    conn = connect(path)
    session_id = propose_decision(
        conn,
        book_id=book_id,
        policy_fn=policy_fn,
        price_lookup=price_lookup,
        universe=universe,
        decision_session=decision_date,
        cutoff_at=cutoff_at,
        execution_session=execution_session,
        decision_snapshot_id=decision_snapshot_id,
        manifest_sha256=manifest_sha256,
    )
    typer.echo(f"Proposed session {session_id} (execution session {execution_session})")
    for order in list_orders(conn, session_id):
        typer.echo(f"  {order.side} {order.quantity} {order.instrument_id}")
    conn.close()


@paper_app.command("settle-decision")
def paper_settle_decision(
    path: Path = typer.Option(..., "--path", help="SQLite workspace database file."),
    book_id: str = typer.Option(..., "--book-id"),
    session_id: str = typer.Option(..., "--session-id"),
    fixtures_dir: Path = typer.Option(
        ..., "--fixtures", help="Directory containing bars.parquet."
    ),
    execution_session: str = typer.Option(
        ..., "--execution-session", help="ISO date (YYYY-MM-DD) of the execution-session open."
    ),
    settlement_snapshot_id: str = typer.Option(
        ..., "--settlement-snapshot-id", help="id of the dataset_snapshot known at settlement."
    ),
) -> None:
    """Resolve every proposed order in a session against execution-session
    open prices, then reconcile the session (Week 10)."""
    import datetime

    import polars as pl

    bars = pl.read_parquet(fixtures_dir / "bars.parquet")
    price_lookup = build_price_lookup(bars)
    execution_date = datetime.date.fromisoformat(execution_session)

    conn = connect(path)
    outcome = settle_decision(
        conn,
        book_id=book_id,
        session_id=session_id,
        execution_session=execution_date,
        price_lookup=price_lookup,
        settlement_snapshot_id=settlement_snapshot_id,
        occurred_at=datetime.datetime.now(datetime.UTC).isoformat(),
    )
    typer.echo(f"Session {session_id}: {outcome}")
    for order in list_orders(conn, session_id):
        typer.echo(f"  {order.side} {order.quantity} {order.instrument_id}: {order.status}")
    conn.close()


def run() -> None:
    app()


if __name__ == "__main__":
    run()
