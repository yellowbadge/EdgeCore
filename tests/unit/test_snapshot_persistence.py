"""persist_dataset_snapshot (Week 11): dataset_snapshot/dataset_asset
rows from a SnapshotManifest.

record_validation_result is exercised once its TODO(human) is implemented.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from edgecore.data.manifest import DatasetAssetRecord, SnapshotManifest
from edgecore.data.snapshot_persistence import persist_dataset_snapshot, record_validation_result
from edgecore.db.connection import connect
from edgecore.db.migrate import migrate


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = connect(tmp_path / "workspace.sqlite3")
    migrate(connection)
    connection.execute(
        "INSERT INTO workspace (id, name, created_at) VALUES ('ws-1', 'ws', '2026-01-01T00:00:00Z')"
    )
    return connection


def _manifest() -> SnapshotManifest:
    return SnapshotManifest(
        source="synthetic",
        license_ref="internal-synthetic",
        allow_export=True,
        valid_from="2024-01-01",
        valid_to="2025-12-31",
        cutoff_policy="post_close_17:30_utc",
        schema_version="bars-v1,actions-v1",
        assets=[
            DatasetAssetRecord(
                dataset_kind="bars", relative_path="bars.parquet", sha256="cafe", row_count=514
            ),
            DatasetAssetRecord(
                dataset_kind="actions",
                relative_path="actions.parquet",
                sha256="beef",
                row_count=12,
            ),
        ],
    )


def test_persist_dataset_snapshot_writes_snapshot_and_assets(conn: sqlite3.Connection) -> None:
    manifest = _manifest()

    snapshot_id = persist_dataset_snapshot(
        conn, workspace_id="ws-1", manifest=manifest, created_at="2026-02-01T00:00:00Z"
    )

    row = conn.execute(
        "SELECT workspace_id, manifest_sha256, validation_status, allow_export "
        "FROM dataset_snapshot WHERE id = ?",
        (snapshot_id,),
    ).fetchone()
    assert tuple(row) == ("ws-1", manifest.manifest_sha256(), "pending", 1)

    assets = conn.execute(
        "SELECT dataset_kind, relative_path, sha256, row_count FROM dataset_asset "
        "WHERE snapshot_id = ? ORDER BY dataset_kind",
        (snapshot_id,),
    ).fetchall()
    assert [tuple(a) for a in assets] == [
        ("actions", "actions.parquet", "beef", 12),
        ("bars", "bars.parquet", "cafe", 514),
    ]


def test_record_validation_result_passes_with_no_violations(conn: sqlite3.Connection) -> None:
    snapshot_id = persist_dataset_snapshot(
        conn, workspace_id="ws-1", manifest=_manifest(), created_at="2026-02-01T00:00:00Z"
    )

    status = record_validation_result(conn, snapshot_id=snapshot_id, violations=pl.DataFrame())

    assert status == "passed"
    row = conn.execute(
        "SELECT validation_status FROM dataset_snapshot WHERE id = ?", (snapshot_id,)
    ).fetchone()
    assert tuple(row) == ("passed",)
    assert conn.execute(
        "SELECT COUNT(*) FROM validation_issue WHERE snapshot_id = ?", (snapshot_id,)
    ).fetchone()[0] == 0


def test_record_validation_result_fails_and_writes_one_issue_per_violation(
    conn: sqlite3.Connection,
) -> None:
    snapshot_id = persist_dataset_snapshot(
        conn, workspace_id="ws-1", manifest=_manifest(), created_at="2026-02-01T00:00:00Z"
    )
    violations = pl.DataFrame(
        {
            "instrument_id": ["EC-SYN-0001", "EC-SYN-0002"],
            "session": [date(2024, 3, 1), date(2024, 3, 4)],
        }
    )

    status = record_validation_result(conn, snapshot_id=snapshot_id, violations=violations)

    assert status == "failed"
    snapshot_row = conn.execute(
        "SELECT validation_status FROM dataset_snapshot WHERE id = ?", (snapshot_id,)
    ).fetchone()
    assert tuple(snapshot_row) == ("failed",)

    issues = conn.execute(
        "SELECT severity, code, instrument_id, session_date, detail_json, asset_id "
        "FROM validation_issue WHERE snapshot_id = ? ORDER BY session_date",
        (snapshot_id,),
    ).fetchall()
    assert len(issues) == 2
    assert issues[0]["severity"] == "blocking"
    assert issues[0]["code"] == "future_known_at"
    assert issues[0]["instrument_id"] is None
    assert issues[0]["session_date"] == "2024-03-01"
    assert json.loads(issues[0]["detail_json"]) == {"instrument_id": "EC-SYN-0001"}
    assert issues[0]["asset_id"] is not None
