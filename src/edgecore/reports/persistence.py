"""Persist a `BenchmarkReport` into the workspace SQLite schema (blueprint
§05): one `experiment`/`experiment_spec`, one `run` per arm, `metric` rows
for each arm's holdout-window numbers, one `artifact` row for the shared
text report, and one `comparison` tying every arm's run together via
`comparison_member`.

Scope note: `run_benchmark` computes every arm synchronously in one CLI
invocation, not through a staged orchestrator, so there is no real
`queued` -> `validating` -> `training` -> `simulating` -> `reporting`
timeline to recover. Each `run` row is written straight to its terminal
`succeeded` status with a single `run_event` recording that it was
computed by the benchmark runner in one shot, rather than fabricating a
stage-by-stage history that did not actually happen that way.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from edgecore.data.manifest import sha256_file
from edgecore.paper.book import new_id
from edgecore.reports.benchmark import BenchmarkReport

_PRIMARY_ARM = "E_adaptive_hurdle"
"""The shared text report is attached as an artifact to this arm's run --
it's the primary-comparison arm (blueprint: "The primary comparison is E
versus D; only this isolates the adaptive gate"), not an arbitrary pick."""


def _hash_json(payload: object) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def persist_benchmark_run(
    conn: sqlite3.Connection,
    *,
    workspace_id: str,
    title: str,
    snapshot_id: str,
    config: dict[str, object],
    report: BenchmarkReport,
    report_path: Path,
    code_revision: str,
    environment_sha256: str,
    now: str,
) -> dict[str, str]:
    """Write the full set of rows for one benchmark invocation.

    Returns a mapping of every arm name to its `run.id`, plus
    `"comparison_id"` -> the `comparison.id` tying them together.
    """
    experiment_id = new_id()
    conn.execute("BEGIN")
    try:
        conn.execute(
            "INSERT INTO experiment (id, workspace_id, title, created_at) VALUES (?, ?, ?, ?)",
            (experiment_id, workspace_id, title, now),
        )

        config_json = json.dumps(config, sort_keys=True, separators=(",", ":"))
        spec_id = new_id()
        conn.execute(
            """
            INSERT INTO experiment_spec
                (id, experiment_id, snapshot_id, parent_spec_id, config_json,
                 spec_sha256, frozen_at)
            VALUES (?, ?, ?, NULL, ?, ?, ?)
            """,
            (spec_id, experiment_id, snapshot_id, config_json, _hash_json(config), now),
        )

        # attempt_no distinguishes each arm's run under the shared spec --
        # not a retry of the same arm (no arm here is ever retried), just
        # satisfying `run`'s (spec_id, attempt_no) uniqueness so seven
        # arms can share one frozen experiment_spec.
        run_ids: dict[str, str] = {}
        for attempt_no, arm_name in enumerate(report.arms, start=1):
            run_id = new_id()
            conn.execute(
                """
                INSERT INTO run
                    (id, spec_id, attempt_no, status, code_revision,
                     environment_sha256, queued_at, started_at, ended_at)
                VALUES (?, ?, ?, 'succeeded', ?, ?, ?, ?, ?)
                """,
                (run_id, spec_id, attempt_no, code_revision, environment_sha256, now, now, now),
            )
            conn.execute(
                """
                INSERT INTO run_event
                    (id, run_id, seq, occurred_at, stage, event_type, payload_json)
                VALUES (?, ?, 1, ?, 'reporting', 'computed_by_benchmark_runner', '{}')
                """,
                (new_id(), run_id, now),
            )
            run_ids[arm_name] = run_id

        for arm_name, metrics in report.arms.items():
            run_id = run_ids[arm_name]
            for metric_key, value, unit in (
                ("net_sharpe", metrics.net_sharpe, "ratio"),
                ("one_way_turnover", metrics.one_way_turnover, "fraction"),
                ("max_drawdown", metrics.max_drawdown, "fraction"),
                ("cost_drag", metrics.cost_drag, "fraction"),
            ):
                status = "defined" if value is not None else "undefined_insufficient_history"
                conn.execute(
                    """
                    INSERT INTO metric
                        (run_id, split_name, scenario, metric_key, value, metric_status, unit)
                    VALUES (?, 'holdout', 'baseline', ?, ?, ?, ?)
                    """,
                    (run_id, metric_key, value, status, unit),
                )

        artifact_id = new_id()
        conn.execute(
            """
            INSERT INTO artifact
                (id, run_id, kind, relative_path, sha256, schema_version, size_bytes, created_at)
            VALUES (?, ?, 'benchmark_text_report', ?, ?, 'report-v1', ?, ?)
            """,
            (
                artifact_id,
                run_ids[_PRIMARY_ARM],
                str(report_path),
                sha256_file(report_path),
                report_path.stat().st_size,
                now,
            ),
        )

        comparison_id = new_id()
        protocol_payload = {
            "block_length": report.primary_comparison.block_length,
            "n_resamples": report.primary_comparison.n_resamples,
            "split": {
                "train": [str(d) for d in report.split.train],
                "tune": [str(d) for d in report.split.tune],
                "test": [str(d) for d in report.split.test],
            },
        }
        conn.execute(
            """
            INSERT INTO comparison
                (id, workspace_id, primary_metric, protocol_sha256, alignment_status, created_at)
            VALUES (?, ?, 'net_sharpe', ?, 'aligned', ?)
            """,
            (comparison_id, workspace_id, _hash_json(protocol_payload), now),
        )
        for arm_name, run_id in run_ids.items():
            conn.execute(
                "INSERT INTO comparison_member (comparison_id, run_id, role) VALUES (?, ?, ?)",
                (comparison_id, run_id, arm_name),
            )

        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise

    result = dict(run_ids)
    result["comparison_id"] = comparison_id
    return result
