"""Evidence gathering from SQLite (no vector DB in v1; policies looked up by dispute_type)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core.db import get_connection


def list_disputes(db_path: str | Path) -> list[dict[str, Any]]:
    """Return summary list of all disputes ordered by ID."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT d.id, d.transaction_id, d.type, d.reason_code, d.opened_at,
                   d.respond_by, d.status, t.amount, t.currency, t.descriptor
            FROM disputes d
            JOIN transactions t ON t.id = d.transaction_id
            ORDER BY d.id
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def gather_evidence(db_path: str | Path, dispute_id: str) -> dict[str, Any] | None:
    """Collect all structured case evidence linked to a single dispute."""
    conn = get_connection(db_path)
    try:
        dispute_row = conn.execute(
            "SELECT * FROM disputes WHERE id = ?",
            (dispute_id,),
        ).fetchone()
        if dispute_row is None:
            return None
        dispute = dict(dispute_row)

        txn_row = conn.execute(
            "SELECT * FROM transactions WHERE id = ?",
            (dispute["transaction_id"],),
        ).fetchone()
        if txn_row is None:
            return None
        transaction = dict(txn_row)

        shipment_rows = conn.execute(
            "SELECT * FROM shipments WHERE transaction_id = ? ORDER BY id",
            (transaction["id"],),
        ).fetchall()
        shipments = [dict(r) for r in shipment_rows]

        prior_rows = conn.execute(
            """
            SELECT * FROM transactions
            WHERE payment_credential_hash = ? AND id != ?
            ORDER BY created_at DESC, id ASC
            """,
            (transaction["payment_credential_hash"], transaction["id"]),
        ).fetchall()
        prior_transactions = [dict(r) for r in prior_rows]

        disputed_rows = conn.execute("SELECT DISTINCT transaction_id FROM disputes").fetchall()
        disputed_transaction_ids = {r["transaction_id"] for r in disputed_rows}

        policy_row = conn.execute(
            "SELECT * FROM policies WHERE dispute_type = ? ORDER BY id LIMIT 1",
            (dispute["type"],),
        ).fetchone()
        policy = dict(policy_row) if policy_row is not None else None

        missing_evidence: list[str] = []
        if dispute["type"] == "not_received" and not shipments:
            missing_evidence.append("shipment_record")
        if policy is None:
            missing_evidence.append("policy_document")

        return {
            "dispute": dispute,
            "transaction": transaction,
            "shipments": shipments,
            "prior_transactions": prior_transactions,
            "disputed_transaction_ids": disputed_transaction_ids,
            "policy": policy,
            "missing_evidence": missing_evidence,
        }
    finally:
        conn.close()
