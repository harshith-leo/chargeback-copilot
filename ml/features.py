"""Shared feature definitions and extraction for train and serve (zero train/serve skew)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from core.rules import RuleResult, parse_iso

FEATURE_COLUMNS: list[str] = [
    "is_fraud",
    "amount",
    "avs_match",
    "days_to_respond_remaining",
    "descriptor_match",
    "has_shipment",
    "is_delivered",
    "has_signature",
    "has_tracking",
    "ce3_qualifying_count",
    "ce3_match",
    "prior_undisputed_count",
    "customer_tenure_days",
    "shipping_delay_days",
]

FEATURE_LABELS: dict[str, str] = {
    "is_fraud": "Dispute type is fraud (10.4)",
    "amount": "Transaction amount ($)",
    "avs_match": "AVS match",
    "days_to_respond_remaining": "Days remaining to respond",
    "descriptor_match": "Billing descriptor matches merchant",
    "has_shipment": "Shipment record exists",
    "is_delivered": "Package marked delivered",
    "has_signature": "Delivery signature captured",
    "has_tracking": "Carrier tracking number present",
    "ce3_qualifying_count": "Simplified CE 3.0 qualifying prior txns",
    "ce3_match": "Simplified CE 3.0 met (>=2 txns)",
    "prior_undisputed_count": "Prior undisputed merchant txns",
    "customer_tenure_days": "Customer tenure (days)",
    "shipping_delay_days": "Shipping transit days",
}


def dataframe_from_historical(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert historical_cases SQLite rows into a feature DataFrame matching FEATURE_COLUMNS."""
    df = pd.DataFrame(rows)
    df["is_fraud"] = (df["dispute_type"] == "fraud").astype(int)
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def extract_case_features(
    evidence: dict[str, Any],
    rule_results: list[RuleResult],
    as_of: datetime,
) -> dict[str, float]:
    """Extract pre-outcome model features for a live dispute case."""
    dispute = evidence["dispute"]
    txn = evidence["transaction"]
    shipments = evidence.get("shipments", [])
    prior_txns = evidence.get("prior_transactions", [])
    disputed_txn_ids: set[str] = evidence.get("disputed_transaction_ids", set())

    rules_by_name = {r.rule: r for r in rule_results}
    desc_rule = rules_by_name.get("descriptor_match")
    ce3_rule = rules_by_name.get("ce3_0")

    respond_by = parse_iso(dispute["respond_by"])
    txn_created = parse_iso(txn["created_at"])
    days_remaining = (respond_by.date() - as_of.date()).days

    has_shipment = 1.0 if shipments else 0.0
    delivered_ships = [
        s
        for s in shipments
        if str(s.get("status", "")).strip().lower() == "delivered" and bool(s.get("delivered_at"))
    ]
    is_delivered = 1.0 if delivered_ships else 0.0
    has_tracking = 1.0 if any(bool(s.get("tracking_no")) for s in shipments) else 0.0
    has_signature = 1.0 if any(bool(s.get("signature")) for s in delivered_ships) else 0.0

    if delivered_ships:
        best_ship = max(delivered_ships, key=lambda s: int(bool(s.get("signature"))))
        shipping_delay_days = float(max(0, (parse_iso(best_ship["delivered_at"]).date() - txn_created.date()).days))
    elif shipments:
        shipping_delay_days = float(max(0, (as_of.date() - txn_created.date()).days))
    else:
        shipping_delay_days = 0.0

    undisputed_prior = [p for p in prior_txns if p["id"] not in disputed_txn_ids and p["id"] != txn["id"]]
    prior_undisputed_count = float(len(undisputed_prior))
    if undisputed_prior:
        earliest_prior = min(parse_iso(p["created_at"]) for p in undisputed_prior)
        customer_tenure_days = float(max(1, (parse_iso(dispute["opened_at"]).date() - earliest_prior.date()).days))
    else:
        customer_tenure_days = float(max(1, (parse_iso(dispute["opened_at"]).date() - txn_created.date()).days))

    is_fraud = 1.0 if dispute["type"] == "fraud" else 0.0
    ce3_qualifying_count = float(len(ce3_rule.source_ids)) if (ce3_rule and is_fraud) else 0.0
    ce3_match = 1.0 if (ce3_rule and ce3_rule.status == "pass") else 0.0
    descriptor_match = 1.0 if (desc_rule and desc_rule.status == "pass") else 0.0

    return {
        "is_fraud": is_fraud,
        "amount": float(txn["amount"]),
        "avs_match": float(int(bool(txn.get("avs_match")))),
        "days_to_respond_remaining": float(days_remaining),
        "descriptor_match": descriptor_match,
        "has_shipment": has_shipment,
        "is_delivered": is_delivered,
        "has_signature": has_signature,
        "has_tracking": has_tracking,
        "ce3_qualifying_count": ce3_qualifying_count,
        "ce3_match": ce3_match,
        "prior_undisputed_count": prior_undisputed_count,
        "customer_tenure_days": customer_tenure_days,
        "shipping_delay_days": shipping_delay_days,
    }
