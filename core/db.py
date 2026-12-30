"""SQLite schema management and connection helpers."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS transactions (
    id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    amount REAL NOT NULL,
    currency TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payment_credential_hash TEXT NOT NULL,
    device_id TEXT NOT NULL,
    ip TEXT NOT NULL,
    shipping_address TEXT NOT NULL,
    descriptor TEXT NOT NULL,
    avs_match INTEGER NOT NULL CHECK (avs_match IN (0, 1))
);

CREATE TABLE IF NOT EXISTS shipments (
    id TEXT PRIMARY KEY,
    transaction_id TEXT NOT NULL,
    status TEXT NOT NULL,
    delivered_at TEXT,
    signature INTEGER NOT NULL CHECK (signature IN (0, 1)),
    tracking_no TEXT,
    FOREIGN KEY (transaction_id) REFERENCES transactions(id)
);

CREATE TABLE IF NOT EXISTS policies (
    id TEXT PRIMARY KEY,
    dispute_type TEXT NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS disputes (
    id TEXT PRIMARY KEY,
    transaction_id TEXT NOT NULL,
    type TEXT NOT NULL CHECK (type IN ('fraud', 'not_received')),
    reason_code TEXT NOT NULL,
    opened_at TEXT NOT NULL,
    respond_by TEXT NOT NULL,
    customer_message TEXT NOT NULL,
    status TEXT NOT NULL,
    FOREIGN KEY (transaction_id) REFERENCES transactions(id)
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dispute_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    event TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL,
    FOREIGN KEY (dispute_id) REFERENCES disputes(id)
);

CREATE TABLE IF NOT EXISTS historical_cases (
    case_id TEXT PRIMARY KEY,
    dispute_type TEXT NOT NULL CHECK (dispute_type IN ('fraud', 'not_received')),
    opened_at TEXT NOT NULL,
    amount REAL NOT NULL,
    avs_match INTEGER NOT NULL CHECK (avs_match IN (0, 1)),
    days_to_respond_remaining INTEGER NOT NULL,
    descriptor_match INTEGER NOT NULL CHECK (descriptor_match IN (0, 1)),
    has_shipment INTEGER NOT NULL CHECK (has_shipment IN (0, 1)),
    is_delivered INTEGER NOT NULL CHECK (is_delivered IN (0, 1)),
    has_signature INTEGER NOT NULL CHECK (has_signature IN (0, 1)),
    has_tracking INTEGER NOT NULL CHECK (has_tracking IN (0, 1)),
    ce3_qualifying_count INTEGER NOT NULL,
    ce3_match INTEGER NOT NULL CHECK (ce3_match IN (0, 1)),
    prior_undisputed_count INTEGER NOT NULL,
    customer_tenure_days INTEGER NOT NULL,
    shipping_delay_days INTEGER NOT NULL,
    outcome INTEGER NOT NULL CHECK (outcome IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_txns_credential ON transactions(payment_credential_hash);
CREATE INDEX IF NOT EXISTS idx_shipments_txn ON shipments(transaction_id);
CREATE INDEX IF NOT EXISTS idx_disputes_txn ON disputes(transaction_id);
CREATE INDEX IF NOT EXISTS idx_audit_dispute ON audit_log(dispute_id);
CREATE INDEX IF NOT EXISTS idx_hist_type_opened ON historical_cases(dispute_type, opened_at);
"""


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str | Path) -> None:
    conn = get_connection(db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()


def reset_db(db_path: str | Path) -> None:
    path = Path(db_path)
    if path.exists():
        path.unlink()
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(f"{path}{suffix}")
        if sidecar.exists():
            sidecar.unlink()
    init_db(path)
