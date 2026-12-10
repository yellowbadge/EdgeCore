"""Persist a `SnapshotManifest` (and its validation result) into the
workspace SQLite schema (blueprint §05): `dataset_snapshot` + one
`dataset_asset` row per manifest asset, and -- once `fixtures validate`
has run -- the validation outcome (Week 11: this was the last piece of
`fixtures build`/`validate` output that stayed off-database, requiring
a `dataset_snapshot` row to be inserted by hand before `bench run
--snapshot-id` would work; see DECISIONS.md).
"""

from __future__ import annotations

import json
import sqlite3

import polars as pl

from edgecore.data.manifest import SnapshotManifest
from edgecore.paper.book import new_id


def persist_dataset_snapshot(
    conn: sqlite3.Connection, *, workspace_id: str, manifest: SnapshotManifest, created_at: str
) -> str:
    """Insert one `dataset_snapshot` row (status `pending` -- nothing has
    been validated yet) plus one `dataset_asset` row per manifest asset.
    Returns the new snapshot id.
    """
    snapshot_id = new_id()
    conn.execute("BEGIN")
    try:
        conn.execute(
            """
            INSERT INTO dataset_snapshot
                (id, workspace_id, manifest_sha256, schema_version, source, license_ref,
                 allow_export, valid_from, valid_to, cutoff_policy, validation_status,
                 created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
            """,
            (
                snapshot_id,
                workspace_id,
                manifest.manifest_sha256(),
                manifest.schema_version,
                manifest.source,
                manifest.license_ref,
                int(manifest.allow_export),
                manifest.valid_from,
                manifest.valid_to,
                manifest.cutoff_policy,
                created_at,
            ),
        )
        for asset in manifest.assets:
            conn.execute(
                """
                INSERT INTO dataset_asset
                    (id, snapshot_id, dataset_kind, relative_path, sha256, row_count)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (new_id(), snapshot_id, asset.dataset_kind, asset.relative_path, asset.sha256,
                 asset.row_count),
            )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return snapshot_id


def record_validation_result(
    conn: sqlite3.Connection, *, snapshot_id: str, violations: pl.DataFrame
) -> str:
    """Update `dataset_snapshot.validation_status` to `passed` or `failed`
    from `fixtures validate`'s no-future-data check, and -- TODO(human) --
    decide how to persist a failure's detail.

    `violations` is the bars rows (if any) where `known_at` precedes
    `session` -- the exact DataFrame `fixtures validate` already computes
    and reports to the console. If it's empty, this is purely mechanical:
    mark the snapshot `passed`. If it's non-empty, you need to decide how
    much detail to keep in `validation_issue` (schema: severity, code,
    instrument_id, session_date, detail_json) -- one row per violating
    (instrument, session) pair, or one aggregate row with a count/sample
    in detail_json? Either is defensible; pick one and say why in a
    one-line comment. Mark the snapshot `failed` either way.

    Returns the final validation_status ('passed' or 'failed').
    """
    status = "failed" if violations.height else "passed"
    conn.execute("BEGIN")
    try:
        conn.execute(
            "UPDATE dataset_snapshot SET validation_status = ? WHERE id = ?",
            (status, snapshot_id),
        )
        if violations.height:
            # One row per violation (not one aggregate row): each failure
            # names a specific instrument/session a downstream run could
            # exclude, which a single count-and-sample row can't support.
            asset_row = conn.execute(
                "SELECT id FROM dataset_asset WHERE snapshot_id = ? AND dataset_kind = 'bars'",
                (snapshot_id,),
            ).fetchone()
            asset_id = asset_row[0] if asset_row is not None else None
            for row in violations.iter_rows(named=True):
                # instrument_id is a real FK to `instrument(id)`, which nothing
                # in this codebase populates yet for synthetic fixtures -- the
                # violating instrument's id goes in detail_json instead so the
                # insert doesn't fail under `PRAGMA foreign_keys = ON`.
                detail_json = json.dumps({"instrument_id": row["instrument_id"]})
                conn.execute(
                    """
                    INSERT INTO validation_issue
                        (id, snapshot_id, severity, code, asset_id, instrument_id, session_date,
                         detail_json)
                    VALUES (?, ?, 'blocking', 'future_known_at', ?, NULL, ?, ?)
                    """,
                    (new_id(), snapshot_id, asset_id, str(row["session"]), detail_json),
                )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return status
