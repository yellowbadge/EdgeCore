"""persist_benchmark_run (Week 8): experiment/run/metric/artifact/
comparison rows for one BenchmarkReport."""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import pytest

from edgecore.db.connection import connect
from edgecore.db.migrate import migrate
from edgecore.reports.benchmark import ArmMetrics, BenchmarkReport
from edgecore.reports.bootstrap import BootstrapResult
from edgecore.reports.persistence import persist_benchmark_run
from edgecore.reports.splits import PurgedSplit


def _seed_workspace_and_snapshot(conn: sqlite3.Connection) -> None:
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


def _report(net_sharpe_e: float | None) -> BenchmarkReport:
    split = PurgedSplit(
        train=[date(2026, 1, 1)], tune=[date(2026, 1, 5)], test=[date(2026, 1, 8)]
    )
    arms = {
        "A_momentum": ArmMetrics(
            name="A_momentum",
            net_sharpe=0.5,
            one_way_turnover=0.1,
            max_drawdown=0.2,
            cost_drag=0.01,
            daily_net_returns=[0.001, 0.002],
        ),
        "E_adaptive_hurdle": ArmMetrics(
            name="E_adaptive_hurdle",
            net_sharpe=net_sharpe_e,
            one_way_turnover=0.0,
            max_drawdown=0.0,
            cost_drag=0.0,
            daily_net_returns=[0.0, 0.0],
        ),
    }
    primary_comparison = BootstrapResult(
        mean_diff=0.0, ci_lower=0.0, ci_upper=0.0, block_length=5, n_resamples=100
    )
    return BenchmarkReport(split=split, arms=arms, primary_comparison=primary_comparison)


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = connect(tmp_path / "workspace.sqlite3")
    migrate(connection)
    _seed_workspace_and_snapshot(connection)
    return connection


def test_persist_benchmark_run_writes_one_run_per_arm(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    report_path = tmp_path / "report.txt"
    report_path.write_text("hello report")

    result = persist_benchmark_run(
        conn,
        workspace_id="ws-1",
        title="test run",
        snapshot_id="snap-1",
        config={"top_k": 5},
        report=_report(net_sharpe_e=0.75),
        report_path=report_path,
        code_revision="abc123",
        environment_sha256="envsha",
        now="2026-02-01T00:00:00Z",
    )

    assert set(result) == {"A_momentum", "E_adaptive_hurdle", "comparison_id"}
    run_count = conn.execute("SELECT COUNT(*) FROM run").fetchone()[0]
    assert run_count == 2

    members = conn.execute(
        "SELECT role FROM comparison_member WHERE comparison_id = ?", (result["comparison_id"],)
    ).fetchall()
    assert {row[0] for row in members} == {"A_momentum", "E_adaptive_hurdle"}

    sharpe_row = conn.execute(
        "SELECT value, metric_status FROM metric WHERE run_id = ? AND metric_key = 'net_sharpe'",
        (result["A_momentum"],),
    ).fetchone()
    assert tuple(sharpe_row) == (0.5, "defined")


def test_persist_benchmark_run_marks_undefined_sharpe(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    report_path = tmp_path / "report.txt"
    report_path.write_text("hello report")

    result = persist_benchmark_run(
        conn,
        workspace_id="ws-1",
        title="test run",
        snapshot_id="snap-1",
        config={},
        report=_report(net_sharpe_e=None),
        report_path=report_path,
        code_revision="abc123",
        environment_sha256="envsha",
        now="2026-02-01T00:00:00Z",
    )

    sharpe_row = conn.execute(
        "SELECT value, metric_status FROM metric WHERE run_id = ? AND metric_key = 'net_sharpe'",
        (result["E_adaptive_hurdle"],),
    ).fetchone()
    assert tuple(sharpe_row) == (None, "undefined_insufficient_history")


def test_persist_benchmark_run_attaches_artifact_to_primary_arm(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    report_path = tmp_path / "report.txt"
    report_path.write_text("hello report")

    result = persist_benchmark_run(
        conn,
        workspace_id="ws-1",
        title="test run",
        snapshot_id="snap-1",
        config={},
        report=_report(net_sharpe_e=0.1),
        report_path=report_path,
        code_revision="abc123",
        environment_sha256="envsha",
        now="2026-02-01T00:00:00Z",
    )

    artifact_run_id = conn.execute("SELECT run_id FROM artifact").fetchone()[0]
    assert artifact_run_id == result["E_adaptive_hurdle"]
