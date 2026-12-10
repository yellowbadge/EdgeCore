-- EdgeCore schema v1 (blueprint §05 "Backend Schema").
-- Applied with PRAGMA foreign_keys=ON and journal_mode=WAL (see db/connection.py).
-- IDs are ULID-style text for owner-visible entities; hashes are separate columns.
-- Money: INR cash as integer paise. Paper quantities as integer shares.
-- Weights/returns/metrics: finite decimal fractions, compared with tolerances
-- at the application layer, not in SQL.

PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------------
-- workspace: single local workspace initially. All top-level records scoped
-- by workspace_id; cross-scope foreign links are rejected by the service and
-- composite foreign keys below where needed.
-- ---------------------------------------------------------------------------
CREATE TABLE workspace (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    timezone    TEXT NOT NULL DEFAULT 'Asia/Kolkata',
    created_at  TEXT NOT NULL  -- UTC ISO-8601
);

-- ---------------------------------------------------------------------------
-- instrument / instrument_symbol: stable instrument IDs rather than ticker
-- strings. Ticker/sector history is effective-dated.
-- ---------------------------------------------------------------------------
CREATE TABLE instrument (
    id        TEXT PRIMARY KEY,
    exchange  TEXT NOT NULL,
    currency  TEXT NOT NULL DEFAULT 'INR',
    isin      TEXT
);

CREATE TABLE instrument_symbol (
    instrument_id   TEXT NOT NULL REFERENCES instrument(id),
    symbol          TEXT NOT NULL,
    effective_from  TEXT NOT NULL,
    effective_to    TEXT,            -- NULL = still current
    known_at        TEXT NOT NULL,   -- when this mapping became knowable (point-in-time)
    PRIMARY KEY (instrument_id, effective_from)
);
-- Unique exchange/symbol validity window is enforced at import time (requires
-- overlap-range logic SQLite CHECK cannot express); see data/validation.py.
CREATE INDEX idx_instrument_symbol_symbol ON instrument_symbol(symbol, effective_from);

-- ---------------------------------------------------------------------------
-- dataset_snapshot / dataset_asset: immutable input bundle. Parquet payloads
-- live under dataset_asset.relative_path; SQLite holds references only.
-- ---------------------------------------------------------------------------
CREATE TABLE dataset_snapshot (
    id                 TEXT PRIMARY KEY,
    workspace_id       TEXT NOT NULL REFERENCES workspace(id),
    manifest_sha256    TEXT NOT NULL,
    schema_version     TEXT NOT NULL,
    source             TEXT NOT NULL,
    license_ref        TEXT NOT NULL,
    allow_export       INTEGER NOT NULL CHECK (allow_export IN (0, 1)),
    valid_from         TEXT NOT NULL,
    valid_to           TEXT NOT NULL,
    cutoff_policy      TEXT NOT NULL,
    validation_status  TEXT NOT NULL CHECK (
        validation_status IN ('pending', 'passed', 'failed', 'blocked')
    ),
    created_at         TEXT NOT NULL
);

CREATE TABLE dataset_asset (
    id             TEXT PRIMARY KEY,
    snapshot_id    TEXT NOT NULL REFERENCES dataset_snapshot(id),
    dataset_kind   TEXT NOT NULL CHECK (
        dataset_kind IN ('bars', 'actions', 'universe_membership', 'holdings_seed')
    ),
    relative_path  TEXT NOT NULL,
    sha256         TEXT NOT NULL,
    row_count      INTEGER NOT NULL CHECK (row_count >= 0),
    UNIQUE (snapshot_id, dataset_kind, relative_path)
);

CREATE TABLE validation_issue (
    id             TEXT PRIMARY KEY,
    snapshot_id    TEXT NOT NULL REFERENCES dataset_snapshot(id),
    severity       TEXT NOT NULL CHECK (severity IN ('info', 'warning', 'error', 'blocking')),
    code           TEXT NOT NULL,
    asset_id       TEXT REFERENCES dataset_asset(id),
    instrument_id  TEXT REFERENCES instrument(id),
    session_date   TEXT,
    detail_json    TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX idx_validation_issue_snapshot_severity ON validation_issue(snapshot_id, severity);

-- ---------------------------------------------------------------------------
-- experiment / experiment_spec: immutable run specification. Config stores
-- windows, rule IDs, cost profile, thresholds, constraints and seed.
-- ---------------------------------------------------------------------------
CREATE TABLE experiment (
    id            TEXT PRIMARY KEY,
    workspace_id  TEXT NOT NULL REFERENCES workspace(id),
    title         TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE experiment_spec (
    id              TEXT PRIMARY KEY,
    experiment_id   TEXT NOT NULL REFERENCES experiment(id),
    snapshot_id     TEXT NOT NULL REFERENCES dataset_snapshot(id),
    parent_spec_id  TEXT REFERENCES experiment_spec(id),  -- set by "Clone with changes"
    config_json     TEXT NOT NULL,
    spec_sha256     TEXT NOT NULL,
    frozen_at       TEXT,  -- NULL until "Freeze and run"; immutable after
    UNIQUE (experiment_id, spec_sha256)
);

-- ---------------------------------------------------------------------------
-- run / run_event: one attempt of one frozen spec. Retrying a failed run
-- creates a linked attempt (retry_of_run_id), never a mutated result.
-- ---------------------------------------------------------------------------
CREATE TABLE run (
    id                  TEXT PRIMARY KEY,
    spec_id             TEXT NOT NULL REFERENCES experiment_spec(id),
    attempt_no          INTEGER NOT NULL CHECK (attempt_no >= 1),
    status              TEXT NOT NULL CHECK (
        status IN (
            'queued', 'validating', 'training', 'simulating', 'reporting',
            'succeeded', 'failed', 'cancelled'
        )
    ),
    code_revision       TEXT NOT NULL,
    environment_sha256  TEXT NOT NULL,
    queued_at           TEXT NOT NULL,
    started_at          TEXT,
    ended_at            TEXT,
    retry_of_run_id     TEXT REFERENCES run(id),
    error_code          TEXT,
    UNIQUE (spec_id, attempt_no)
);

CREATE TABLE run_event (
    id           TEXT PRIMARY KEY,
    run_id       TEXT NOT NULL REFERENCES run(id),
    seq          INTEGER NOT NULL CHECK (seq >= 1),
    occurred_at  TEXT NOT NULL,
    stage        TEXT NOT NULL,
    event_type   TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE (run_id, seq)
);

-- ---------------------------------------------------------------------------
-- job: worker lease / idempotency record. Same idempotency_key with a
-- different request_hash is a conflict (409), handled at the service layer.
-- ---------------------------------------------------------------------------
CREATE TABLE job (
    id               TEXT PRIMARY KEY,
    workspace_id     TEXT NOT NULL REFERENCES workspace(id),
    job_type         TEXT NOT NULL,
    target_id        TEXT NOT NULL,
    status           TEXT NOT NULL CHECK (
        status IN ('queued', 'leased', 'running', 'succeeded', 'failed', 'cancelled')
    ),
    idempotency_key  TEXT NOT NULL,
    request_hash     TEXT NOT NULL,
    lease_owner      TEXT,
    lease_expires_at TEXT,
    heartbeat_at     TEXT,
    UNIQUE (workspace_id, job_type, idempotency_key)
);

-- ---------------------------------------------------------------------------
-- artifact: validated output of a run. Comparison/export records reference
-- these, never cached UI results.
-- ---------------------------------------------------------------------------
CREATE TABLE artifact (
    id              TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES run(id),
    kind            TEXT NOT NULL,
    relative_path   TEXT NOT NULL,
    sha256          TEXT NOT NULL,
    schema_version  TEXT NOT NULL,
    size_bytes      INTEGER NOT NULL CHECK (size_bytes >= 0),
    created_at      TEXT NOT NULL,
    UNIQUE (run_id, kind, relative_path)
);

-- ---------------------------------------------------------------------------
-- comparison / comparison_member / metric
-- ---------------------------------------------------------------------------
CREATE TABLE comparison (
    id                TEXT PRIMARY KEY,
    workspace_id      TEXT NOT NULL REFERENCES workspace(id),
    primary_metric    TEXT NOT NULL,
    protocol_sha256   TEXT NOT NULL,
    alignment_status  TEXT NOT NULL CHECK (
        alignment_status IN ('aligned', 'mismatched_universe', 'mismatched_costs', 'mismatched_interval')
    ),
    created_at        TEXT NOT NULL
);

CREATE TABLE comparison_member (
    comparison_id  TEXT NOT NULL REFERENCES comparison(id),
    run_id         TEXT NOT NULL REFERENCES run(id),
    role           TEXT NOT NULL,  -- e.g. 'A'..'F', 'index_bh', 'no_trade_ref'
    PRIMARY KEY (comparison_id, run_id)
);

CREATE TABLE metric (
    run_id         TEXT NOT NULL REFERENCES run(id),
    split_name     TEXT NOT NULL CHECK (split_name IN ('train', 'tuning', 'holdout', 'paper')),
    scenario       TEXT NOT NULL DEFAULT 'baseline',
    metric_key     TEXT NOT NULL,
    value          REAL,     -- NULL when undefined; see metric_status
    metric_status  TEXT NOT NULL DEFAULT 'defined' CHECK (
        metric_status IN ('defined', 'undefined_insufficient_history', 'undefined_blocked')
    ),
    unit           TEXT NOT NULL,
    PRIMARY KEY (run_id, split_name, scenario, metric_key)
);

-- ---------------------------------------------------------------------------
-- paper_book / paper_session / paper_order / paper_fill: forward (paper)
-- observation of a frozen champion policy. Frozen policy is immutable; a
-- version change starts a new book lineage, never edits this one.
-- ---------------------------------------------------------------------------
CREATE TABLE paper_book (
    id                  TEXT PRIMARY KEY,
    workspace_id        TEXT NOT NULL REFERENCES workspace(id),
    champion_run_id     TEXT NOT NULL REFERENCES run(id),
    starting_cash_paise INTEGER NOT NULL CHECK (starting_cash_paise >= 0),
    currency            TEXT NOT NULL DEFAULT 'INR',
    created_at          TEXT NOT NULL,
    status              TEXT NOT NULL CHECK (status IN ('active', 'closed'))
);

CREATE TABLE paper_session (
    id                     TEXT PRIMARY KEY,
    book_id                TEXT NOT NULL REFERENCES paper_book(id),
    decision_session        TEXT NOT NULL,  -- session date this decision is for
    cutoff_at              TEXT NOT NULL,
    decision_committed_at  TEXT,
    execution_session      TEXT NOT NULL,  -- next exchange session, decided at commit time
    decision_snapshot_id   TEXT NOT NULL REFERENCES dataset_snapshot(id),
    settlement_snapshot_id TEXT REFERENCES dataset_snapshot(id),
    state                  TEXT NOT NULL CHECK (
        state IN (
            'draft', 'decision_committed', 'awaiting_execution_data',
            'reconciled', 'blocked', 'skipped'
        )
    ),
    manifest_sha256        TEXT NOT NULL,
    UNIQUE (book_id, decision_session)
);

CREATE TABLE paper_order (
    id               TEXT PRIMARY KEY,
    paper_session_id TEXT NOT NULL REFERENCES paper_session(id),
    instrument_id    TEXT NOT NULL REFERENCES instrument(id),
    side             TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    quantity          INTEGER NOT NULL CHECK (quantity > 0),
    status            TEXT NOT NULL CHECK (
        status IN ('proposed', 'filled', 'unfilled', 'blocked')
    ),
    reason_code       TEXT NOT NULL
);

CREATE TABLE paper_fill (
    id             TEXT PRIMARY KEY,
    order_id       TEXT NOT NULL REFERENCES paper_order(id),
    execution_ref  TEXT NOT NULL,  -- ties fill to a specific permitted execution record
    filled_at      TEXT NOT NULL,
    quantity       INTEGER NOT NULL CHECK (quantity > 0),
    price_paise    INTEGER NOT NULL CHECK (price_paise > 0),
    fee_paise      INTEGER NOT NULL CHECK (fee_paise >= 0),
    UNIQUE (order_id, execution_ref)
);

-- ---------------------------------------------------------------------------
-- ledger_entry: append-only. Adjustments use compensating entries, never
-- edits. Opening balances written once per book.
-- ---------------------------------------------------------------------------
CREATE TABLE ledger_entry (
    id               TEXT PRIMARY KEY,
    book_id          TEXT NOT NULL REFERENCES paper_book(id),
    session_id       TEXT REFERENCES paper_session(id),
    sequence         INTEGER NOT NULL CHECK (sequence >= 1),
    event_type       TEXT NOT NULL CHECK (
        event_type IN ('opening_balance', 'fill', 'fee', 'corporate_action', 'compensating_adjustment')
    ),
    instrument_id    TEXT REFERENCES instrument(id),
    shares_delta     INTEGER NOT NULL DEFAULT 0,
    cash_delta_paise INTEGER NOT NULL DEFAULT 0,
    source_type      TEXT NOT NULL,
    source_id        TEXT NOT NULL,
    idempotency_key  TEXT NOT NULL,
    occurred_at      TEXT NOT NULL,
    UNIQUE (book_id, sequence),
    UNIQUE (book_id, idempotency_key)
);

-- ---------------------------------------------------------------------------
-- export: guard inspects every included asset's license before writing.
-- ---------------------------------------------------------------------------
CREATE TABLE export (
    id              TEXT PRIMARY KEY,
    workspace_id    TEXT NOT NULL REFERENCES workspace(id),
    target_kind     TEXT NOT NULL CHECK (target_kind IN ('run', 'comparison', 'paper_session')),
    target_id       TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (
        status IN ('results_and_provenance', 'local_private', 'blocked_license')
    ),
    relative_path   TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
