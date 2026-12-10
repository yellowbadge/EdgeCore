"""End-to-end CLI golden path: fixtures -> db migrate -> bench run ->
paper create-book / show-book (blueprint §06 Week 6 "Pilot-ready
release"). Exercises the same commands a user would run from a shell."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from edgecore.cli.main import app

runner = CliRunner()


def test_fixtures_build_and_validate(tmp_path: Path) -> None:
    out_dir = tmp_path / "fixtures"
    result = runner.invoke(
        app, ["fixtures", "build", "--out", str(out_dir), "--n-instruments", "6"]
    )
    assert result.exit_code == 0, result.output
    assert (out_dir / "bars.parquet").exists()

    result = runner.invoke(app, ["fixtures", "validate", "--dir", str(out_dir)])
    assert result.exit_code == 0, result.output
    assert "OK" in result.output


def test_fixtures_build_and_validate_persist_snapshot(tmp_path: Path) -> None:
    import sqlite3

    out_dir = tmp_path / "fixtures"
    db_path = tmp_path / "workspace.sqlite3"

    migrate_result = runner.invoke(app, ["db", "migrate", "--path", str(db_path)])
    assert migrate_result.exit_code == 0, migrate_result.output
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO workspace (id, name, created_at) VALUES ('ws-1', 'ws', '2026-01-01T00:00:00Z')"
    )
    conn.commit()
    conn.close()

    build = runner.invoke(
        app,
        [
            "fixtures",
            "build",
            "--out",
            str(out_dir),
            "--n-instruments",
            "6",
            "--persist-db",
            str(db_path),
            "--workspace-id",
            "ws-1",
        ],
    )
    assert build.exit_code == 0, build.output
    assert "Persisted dataset_snapshot" in build.output
    snapshot_id = build.output.split("Persisted dataset_snapshot ")[1].split(" ")[0]

    validate = runner.invoke(
        app,
        [
            "fixtures",
            "validate",
            "--dir",
            str(out_dir),
            "--persist-db",
            str(db_path),
            "--snapshot-id",
            snapshot_id,
        ],
    )
    assert validate.exit_code == 0, validate.output
    assert "validation_status=passed" in validate.output

    conn = sqlite3.connect(db_path)
    status = conn.execute(
        "SELECT validation_status FROM dataset_snapshot WHERE id = ?", (snapshot_id,)
    ).fetchone()
    conn.close()
    assert status == ("passed",)


def test_db_migrate_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "workspace.sqlite3"
    first = runner.invoke(app, ["db", "migrate", "--path", str(db_path)])
    assert first.exit_code == 0, first.output
    assert "Applied migrations" in first.output

    second = runner.invoke(app, ["db", "migrate", "--path", str(db_path)])
    assert second.exit_code == 0, second.output
    assert "nothing to apply" in second.output


def test_bench_run_writes_report(tmp_path: Path) -> None:
    out_dir = tmp_path / "fixtures"
    build = runner.invoke(
        app, ["fixtures", "build", "--out", str(out_dir), "--n-instruments", "6"]
    )
    assert build.exit_code == 0, build.output

    report_path = tmp_path / "report.txt"
    result = runner.invoke(
        app,
        [
            "bench",
            "run",
            "--fixtures",
            str(out_dir),
            "--out",
            str(report_path),
            "--top-k",
            "3",
            "--train-frac",
            "0.4",
            "--tune-frac",
            "0.3",
        ],
    )
    assert result.exit_code == 0, result.output
    assert report_path.exists()
    text = report_path.read_text()
    assert "E_adaptive_hurdle" in text
    assert "research gate" in text.lower()


def test_paper_create_and_show_book(tmp_path: Path) -> None:
    db_path = tmp_path / "workspace.sqlite3"
    runner.invoke(app, ["db", "migrate", "--path", str(db_path)])

    import sqlite3

    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO workspace (id, name, created_at) VALUES ('ws-1', 'ws', '2026-01-01T00:00:00Z')"
    )
    conn.execute(
        """
        INSERT INTO dataset_snapshot
            (id, workspace_id, manifest_sha256, schema_version, source, license_ref,
             allow_export, valid_from, valid_to, cutoff_policy, validation_status, created_at)
        VALUES ('snap-1', 'ws-1', 'deadbeef', 'v1', 'synthetic', 'internal-synthetic', 1,
                '2026-01-01', '2026-01-10', 'post_close_17:30_utc', 'passed',
                '2026-01-01T00:00:00Z')
        """
    )
    conn.execute(
        "INSERT INTO experiment (id, workspace_id, title, created_at) "
        "VALUES ('exp-1', 'ws-1', 'test experiment', '2026-01-01T00:00:00Z')"
    )
    conn.execute(
        """
        INSERT INTO experiment_spec (id, experiment_id, snapshot_id, config_json, spec_sha256)
        VALUES ('spec-1', 'exp-1', 'snap-1', '{}', 'cafebabe')
        """
    )
    conn.execute(
        """
        INSERT INTO run (id, spec_id, attempt_no, status, code_revision,
                          environment_sha256, queued_at)
        VALUES ('run-1', 'spec-1', 1, 'succeeded', 'rev1', 'envsha', '2026-01-01T00:00:00Z')
        """
    )
    conn.commit()
    conn.close()

    create = runner.invoke(
        app,
        [
            "paper",
            "create-book",
            "--path",
            str(db_path),
            "--workspace-id",
            "ws-1",
            "--champion-run-id",
            "run-1",
            "--starting-cash-paise",
            "100000000",
        ],
    )
    assert create.exit_code == 0, create.output
    book_id = create.output.strip().rsplit(" ", 1)[-1]

    show = runner.invoke(app, ["paper", "show-book", "--path", str(db_path), "--book-id", book_id])
    assert show.exit_code == 0, show.output
    assert "cash: 100000000 paise" in show.output
    assert "positions: {}" in show.output


def test_paper_show_book_unknown_id_exits_nonzero(tmp_path: Path) -> None:
    db_path = tmp_path / "workspace.sqlite3"
    runner.invoke(app, ["db", "migrate", "--path", str(db_path)])

    result = runner.invoke(
        app, ["paper", "show-book", "--path", str(db_path), "--book-id", "does-not-exist"]
    )
    assert result.exit_code != 0


def test_bench_run_persists_when_db_flags_given(tmp_path: Path) -> None:
    import sqlite3

    out_dir = tmp_path / "fixtures"
    runner.invoke(app, ["fixtures", "build", "--out", str(out_dir), "--n-instruments", "6"])

    db_path = tmp_path / "workspace.sqlite3"
    runner.invoke(app, ["db", "migrate", "--path", str(db_path)])
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO workspace (id, name, created_at) VALUES ('ws-1', 'ws', '2026-01-01T00:00:00Z')"
    )
    conn.execute(
        """
        INSERT INTO dataset_snapshot
            (id, workspace_id, manifest_sha256, schema_version, source, license_ref,
             allow_export, valid_from, valid_to, cutoff_policy, validation_status, created_at)
        VALUES ('snap-1', 'ws-1', 'deadbeef', 'v1', 'synthetic', 'internal-synthetic', 1,
                '2026-01-01', '2026-01-10', 'post_close_17:30_utc', 'passed',
                '2026-01-01T00:00:00Z')
        """
    )
    conn.commit()
    conn.close()

    report_path = tmp_path / "report.txt"
    result = runner.invoke(
        app,
        [
            "bench",
            "run",
            "--fixtures",
            str(out_dir),
            "--out",
            str(report_path),
            "--persist-db",
            str(db_path),
            "--workspace-id",
            "ws-1",
            "--snapshot-id",
            "snap-1",
            "--title",
            "test benchmark run",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Persisted comparison" in result.output

    conn = sqlite3.connect(db_path)
    run_count = conn.execute("SELECT COUNT(*) FROM run").fetchone()[0]
    assert run_count == 7  # five forecast/policy arms + no_trade_ref + index_bh
    metric_count = conn.execute("SELECT COUNT(*) FROM metric").fetchone()[0]
    assert metric_count == run_count * 4
    artifact_count = conn.execute("SELECT COUNT(*) FROM artifact").fetchone()[0]
    assert artifact_count == 1
    conn.close()


def test_bench_run_persist_db_requires_other_flags(tmp_path: Path) -> None:
    out_dir = tmp_path / "fixtures"
    runner.invoke(app, ["fixtures", "build", "--out", str(out_dir), "--n-instruments", "6"])

    result = runner.invoke(
        app,
        [
            "bench",
            "run",
            "--fixtures",
            str(out_dir),
            "--out",
            str(tmp_path / "report.txt"),
            "--persist-db",
            str(tmp_path / "workspace.sqlite3"),
        ],
    )
    assert result.exit_code != 0


def test_paper_run_loop_golden_path(tmp_path: Path) -> None:
    """fixtures build -> db migrate -> bench run --persist-db -> paper
    create-book -> paper propose-decision -> paper settle-decision ->
    paper show-book, entirely through the CLI (Week 10)."""
    import sqlite3

    out_dir = tmp_path / "fixtures"
    runner.invoke(app, ["fixtures", "build", "--out", str(out_dir), "--n-instruments", "6"])

    db_path = tmp_path / "workspace.sqlite3"
    runner.invoke(app, ["db", "migrate", "--path", str(db_path)])
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO workspace (id, name, created_at) VALUES ('ws-1', 'ws', '2026-01-01T00:00:00Z')"
    )
    conn.execute(
        """
        INSERT INTO dataset_snapshot
            (id, workspace_id, manifest_sha256, schema_version, source, license_ref,
             allow_export, valid_from, valid_to, cutoff_policy, validation_status, created_at)
        VALUES ('snap-1', 'ws-1', 'deadbeef', 'v1', 'synthetic', 'internal-synthetic', 1,
                '2024-01-01', '2025-12-31', 'post_close_17:30_utc', 'passed',
                '2026-01-01T00:00:00Z')
        """
    )
    conn.commit()
    conn.close()

    bench = runner.invoke(
        app,
        [
            "bench",
            "run",
            "--fixtures",
            str(out_dir),
            "--out",
            str(tmp_path / "report.txt"),
            "--persist-db",
            str(db_path),
            "--workspace-id",
            "ws-1",
            "--snapshot-id",
            "snap-1",
            "--title",
            "golden path run",
        ],
    )
    assert bench.exit_code == 0, bench.output
    champion_run_id = next(
        line.split()[1].rstrip(":")
        for line in bench.output.splitlines()
        if line.strip().startswith("run ") and "A_momentum" in line
    )

    create = runner.invoke(
        app,
        [
            "paper",
            "create-book",
            "--path",
            str(db_path),
            "--workspace-id",
            "ws-1",
            "--champion-run-id",
            champion_run_id,
            "--starting-cash-paise",
            "100000000",
        ],
    )
    assert create.exit_code == 0, create.output
    book_id = create.output.strip().rsplit(" ", 1)[-1]

    propose = runner.invoke(
        app,
        [
            "paper",
            "propose-decision",
            "--path",
            str(db_path),
            "--book-id",
            book_id,
            "--fixtures",
            str(out_dir),
            "--decision-session",
            "2024-01-05",
            "--policy",
            "A_momentum",
            "--decision-snapshot-id",
            "snap-1",
            "--manifest-sha256",
            "deadbeef",
        ],
    )
    assert propose.exit_code == 0, propose.output
    session_id = propose.output.splitlines()[0].split()[2]

    settle = runner.invoke(
        app,
        [
            "paper",
            "settle-decision",
            "--path",
            str(db_path),
            "--book-id",
            book_id,
            "--session-id",
            session_id,
            "--fixtures",
            str(out_dir),
            "--execution-session",
            "2024-01-08",
            "--settlement-snapshot-id",
            "snap-1",
        ],
    )
    assert settle.exit_code == 0, settle.output
    assert "reconciled" in settle.output or "blocked" in settle.output

    show = runner.invoke(app, ["paper", "show-book", "--path", str(db_path), "--book-id", book_id])
    assert show.exit_code == 0, show.output
