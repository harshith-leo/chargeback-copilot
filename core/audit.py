"""Hash-chained append-only audit log with tamper verification CLI.

Usage:
    python -m core.audit verify --db-path data/chargeback.db
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.config import get_settings
from core.db import get_connection

GENESIS_HASH = "0" * 64


def _compute_row_hash(
    dispute_id: str,
    timestamp: str,
    event: str,
    payload_json: str,
    prev_hash: str,
) -> str:
    canonical = json.dumps(
        {
            "dispute_id": dispute_id,
            "timestamp": timestamp,
            "event": event,
            "payload_json": payload_json,
            "prev_hash": prev_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def append_event(
    db_path: str | Path,
    dispute_id: str,
    event: str,
    payload: dict[str, Any],
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Append a hash-chained event to audit_log and return the inserted record."""
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload_json = json.dumps(payload, sort_keys=True, default=str)

    conn = get_connection(db_path)
    try:
        prev_row = conn.execute(
            "SELECT hash FROM audit_log ORDER BY id DESC LIMIT 1"
        ).fetchone()
        prev_hash = prev_row["hash"] if prev_row is not None else GENESIS_HASH
        row_hash = _compute_row_hash(dispute_id, ts, event, payload_json, prev_hash)

        cur = conn.execute(
            """
            INSERT INTO audit_log (dispute_id, timestamp, event, payload_json, prev_hash, hash)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (dispute_id, ts, event, payload_json, prev_hash, row_hash),
        )
        conn.commit()
        return {
            "id": cur.lastrowid,
            "dispute_id": dispute_id,
            "timestamp": ts,
            "event": event,
            "payload_json": payload_json,
            "prev_hash": prev_hash,
            "hash": row_hash,
        }
    finally:
        conn.close()


def get_events_for_dispute(db_path: str | Path, dispute_id: str) -> list[dict[str, Any]]:
    """Return all audit log entries for a dispute ordered chronologically."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM audit_log WHERE dispute_id = ? ORDER BY id ASC",
            (dispute_id,),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            try:
                item["payload"] = json.loads(item["payload_json"])
            except json.JSONDecodeError:
                item["payload"] = {}
            out.append(item)
        return out
    finally:
        conn.close()


def verify_audit_log(db_path: str | Path) -> dict[str, Any]:
    """Verify hash-chain integrity across every row in audit_log."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT * FROM audit_log ORDER BY id ASC").fetchall()
    finally:
        conn.close()

    expected_prev = GENESIS_HASH
    for r in rows:
        if r["prev_hash"] != expected_prev:
            return {
                "valid": False,
                "total_rows": len(rows),
                "broken_at_id": r["id"],
                "reason": (
                    f"prev_hash mismatch at row id={r['id']}: "
                    f"expected {expected_prev[:12]}..., got {r['prev_hash'][:12]}..."
                ),
            }
        recomputed = _compute_row_hash(
            r["dispute_id"],
            r["timestamp"],
            r["event"],
            r["payload_json"],
            r["prev_hash"],
        )
        if r["hash"] != recomputed:
            return {
                "valid": False,
                "total_rows": len(rows),
                "broken_at_id": r["id"],
                "reason": (
                    f"hash mismatch (row tampered) at row id={r['id']}: "
                    f"expected {recomputed[:12]}..., got {r['hash'][:12]}..."
                ),
            }
        expected_prev = r["hash"]

    return {
        "valid": True,
        "total_rows": len(rows),
        "broken_at_id": None,
        "reason": None,
    }


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Audit log utilities for chargeback-copilot.")
    sub = parser.add_subparsers(dest="command", required=True)
    v_parser = sub.add_parser("verify", help="Verify integrity of the hash-chained audit_log.")
    v_parser.add_argument("--db-path", default=str(settings.db_path), help="SQLite database path.")
    args = parser.parse_args()

    if args.command == "verify":
        result = verify_audit_log(args.db_path)
        print(json.dumps(result, indent=2))
        if not result["valid"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
