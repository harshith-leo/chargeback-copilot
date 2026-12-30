"""Deterministic rule checks for payment disputes."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from core.config import THRESHOLDS, get_settings

RuleStatus = Literal["pass", "fail", "not_applicable"]


@dataclass(frozen=True)
class RuleResult:
    rule: str
    status: RuleStatus
    reason: str
    source_ids: list[str] = field(default_factory=list)
    required: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "status": self.status,
            "reason": self.reason,
            "source_ids": list(self.source_ids),
            "required": self.required,
        }


def parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalize_descriptor(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _normalize_value(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", value.strip().lower())


def check_deadline(dispute: dict[str, Any], as_of: datetime | None = None) -> RuleResult:
    """Check whether the dispute response deadline has not yet passed."""
    now = as_of or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    respond_by = parse_iso(dispute["respond_by"])
    source_ids = [dispute["id"]]

    if now <= respond_by:
        days_left = (respond_by.date() - now.date()).days
        return RuleResult(
            rule="deadline",
            status="pass",
            reason=f"Response deadline {dispute['respond_by']} has not passed ({days_left} day(s) remaining).",
            source_ids=source_ids,
            required=True,
        )
    days_overdue = (now.date() - respond_by.date()).days
    return RuleResult(
        rule="deadline",
        status="fail",
        reason=f"Response deadline {dispute['respond_by']} has passed ({days_overdue} day(s) overdue).",
        source_ids=source_ids,
        required=True,
    )


def check_descriptor_match(
    transaction: dict[str, Any],
    allowed_descriptors: list[str] | None = None,
) -> RuleResult:
    """Check whether the transaction billing descriptor matches a registered merchant descriptor."""
    descriptors = allowed_descriptors if allowed_descriptors is not None else get_settings().descriptor_list
    txn_desc = transaction.get("descriptor") or ""
    norm_txn = _normalize_descriptor(txn_desc)
    norm_allowed = {_normalize_descriptor(d) for d in descriptors if d}
    source_ids = [transaction["id"]]

    if norm_txn and norm_txn in norm_allowed:
        return RuleResult(
            rule="descriptor_match",
            status="pass",
            reason=f"Transaction descriptor '{txn_desc}' matches registered merchant descriptor.",
            source_ids=source_ids,
            required=True,
        )
    return RuleResult(
        rule="descriptor_match",
        status="fail",
        reason=f"Transaction descriptor '{txn_desc}' does not match any registered merchant descriptor ({', '.join(descriptors)}).",
        source_ids=source_ids,
        required=True,
    )


def check_delivery_proof(
    dispute: dict[str, Any],
    shipments: list[dict[str, Any]],
) -> RuleResult:
    """Check delivery proof for not_received disputes (optional/bonus for fraud)."""
    is_required = dispute["type"] == "not_received"
    if not shipments:
        if is_required:
            return RuleResult(
                rule="delivery_proof",
                status="fail",
                reason="No shipment record found for this transaction; delivery proof is missing.",
                source_ids=[dispute["transaction_id"]],
                required=True,
            )
        return RuleResult(
            rule="delivery_proof",
            status="not_applicable",
            reason="Delivery proof is not required for fraud (10.4) disputes and no shipment record is present.",
            source_ids=[],
            required=False,
        )

    delivered = [
        s
        for s in shipments
        if _normalize_value(s.get("status")) == "delivered"
        and bool(s.get("delivered_at"))
        and bool(s.get("tracking_no"))
    ]
    if delivered:
        best = max(delivered, key=lambda s: int(bool(s.get("signature"))))
        sig_note = "with signature confirmation" if best.get("signature") else "without signature confirmation"
        return RuleResult(
            rule="delivery_proof",
            status="pass",
            reason=f"Shipment {best['id']} delivered on {best['delivered_at']} (tracking {best['tracking_no']}, {sig_note}).",
            source_ids=[best["id"]],
            required=is_required,
        )

    ship_ids = [s["id"] for s in shipments]
    statuses = ", ".join(sorted({str(s.get("status")) for s in shipments}))
    return RuleResult(
        rule="delivery_proof",
        status="fail" if is_required else "not_applicable",
        reason=f"No completed delivery proof found (shipment status: {statuses}; tracking and delivered_at required).",
        source_ids=ship_ids,
        required=is_required,
    )


def check_ce3_0(
    dispute: dict[str, Any],
    transaction: dict[str, Any],
    prior_transactions: list[dict[str, Any]],
    disputed_transaction_ids: set[str],
) -> RuleResult:
    """Simplified version of Visa Compelling Evidence 3.0 (10.4 fraud disputes only).

    Uses the merchant's own transaction history only: requires at least 2 earlier
    undisputed transactions on the same payment_credential_hash, 120 to 365 days
    (inclusive) before the dispute opened_at date, matching the disputed transaction
    on device_id OR ip, plus at least one additional distinct identifier from:
    customer_id, ip, shipping_address, device_id.
    """
    if dispute["type"] != "fraud":
        return RuleResult(
            rule="ce3_0",
            status="not_applicable",
            reason="Simplified version of Visa CE 3.0 applies only to fraud (10.4) disputes.",
            source_ids=[],
            required=False,
        )

    opened_date = parse_iso(dispute["opened_at"]).date()
    qualifying: list[tuple[str, int, list[str]]] = []

    for candidate in prior_transactions:
        cid = candidate["id"]
        if cid == transaction["id"]:
            continue
        if cid in disputed_transaction_ids:
            continue
        if candidate.get("payment_credential_hash") != transaction.get("payment_credential_hash"):
            continue

        cand_date = parse_iso(candidate["created_at"]).date()
        age_days = (opened_date - cand_date).days
        if not (THRESHOLDS.ce3_min_days <= age_days <= THRESHOLDS.ce3_max_days):
            continue

        device_match = _normalize_value(candidate.get("device_id")) != "" and (
            _normalize_value(candidate.get("device_id")) == _normalize_value(transaction.get("device_id"))
        )
        ip_match = _normalize_value(candidate.get("ip")) != "" and (
            _normalize_value(candidate.get("ip")) == _normalize_value(transaction.get("ip"))
        )
        user_match = _normalize_value(candidate.get("customer_id")) != "" and (
            _normalize_value(candidate.get("customer_id")) == _normalize_value(transaction.get("customer_id"))
        )
        addr_match = _normalize_value(candidate.get("shipping_address")) != "" and (
            _normalize_value(candidate.get("shipping_address")) == _normalize_value(transaction.get("shipping_address"))
        )

        if not (device_match or ip_match):
            continue

        matched_fields = [
            name
            for name, ok in (
                ("device_id", device_match),
                ("ip", ip_match),
                ("customer_id", user_match),
                ("shipping_address", addr_match),
            )
            if ok
        ]
        if len(matched_fields) >= 2:
            qualifying.append((cid, age_days, matched_fields))

    qualifying.sort(key=lambda item: item[0])
    source_ids = [item[0] for item in qualifying]

    if len(qualifying) >= THRESHOLDS.ce3_min_qualifying_txns:
        details = "; ".join(f"{cid} ({days}d, matched: {', '.join(fields)})" for cid, days, fields in qualifying)
        return RuleResult(
            rule="ce3_0",
            status="pass",
            reason=(
                f"Simplified version of Visa CE 3.0 met (bonus signal): found {len(qualifying)} qualifying "
                f"undisputed prior transactions in {THRESHOLDS.ce3_min_days}-{THRESHOLDS.ce3_max_days}d window "
                f"using merchant history only [{details}]."
            ),
            source_ids=source_ids,
            required=False,
        )

    return RuleResult(
        rule="ce3_0",
        status="fail",
        reason=(
            f"Simplified version of Visa CE 3.0 not met (bonus signal, not required): found {len(qualifying)} "
            f"of {THRESHOLDS.ce3_min_qualifying_txns} required undisputed prior transactions in "
            f"{THRESHOLDS.ce3_min_days}-{THRESHOLDS.ce3_max_days}d window using merchant history only."
        ),
        source_ids=source_ids,
        required=False,
    )


def evaluate_all_rules(
    dispute: dict[str, Any],
    transaction: dict[str, Any],
    shipments: list[dict[str, Any]],
    prior_transactions: list[dict[str, Any]],
    disputed_transaction_ids: set[str],
    as_of: datetime | None = None,
    allowed_descriptors: list[str] | None = None,
) -> list[RuleResult]:
    """Run all deterministic dispute rules and return ordered results."""
    return [
        check_deadline(dispute, as_of=as_of),
        check_descriptor_match(transaction, allowed_descriptors=allowed_descriptors),
        check_delivery_proof(dispute, shipments),
        check_ce3_0(dispute, transaction, prior_transactions, disputed_transaction_ids),
    ]
