"""EdgeCore CLI. Blueprint §02: "The CLI and API call the same Python domain
services" — these commands are thin wrappers over edgecore.db and
edgecore.data, not a separate code path.
"""

from __future__ import annotations

from pathlib import Path

import typer

from edgecore.data.fixtures import generate_synthetic_bundle, write_bundle
from edgecore.data.manifest import build_manifest
from edgecore.db.connection import connect
from edgecore.db.migrate import current_version, migrate
from edgecore.paper.book import PaperLedgerError, cash_paise, create_book, get_book, positions
from edgecore.reports.benchmark import DEFAULT_TOP_K, run_benchmark
from edgecore.reports.render import render_text_report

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
) -> None:
    """Generate the deterministic synthetic bundle (splits/holidays/delayed/missing-open)."""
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


@fixtures_app.command("validate")
def fixtures_validate(
    directory: Path = typer.Option(..., "--dir", help="Directory containing bars.parquet."),
) -> None:
    """Check the no-future-data invariant: known_at must never precede its own session."""
    import polars as pl

    bars = pl.read_parquet(directory / "bars.parquet")
    violations = bars.filter(pl.col("known_at").dt.date() < pl.col("session"))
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
) -> None:
    """Run the full A-E comparable-arm benchmark against a fixture bundle and
    write the headless text report (blueprint §06 Week 4)."""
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


def run() -> None:
    app()


if __name__ == "__main__":
    run()
