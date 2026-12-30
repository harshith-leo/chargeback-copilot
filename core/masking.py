"""PII masking, prompt-injection detection, and minimal LLM payload builder."""

from __future__ import annotations

import re
from typing import Any

from core.rules import RuleResult

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Za-z0-9.\s]{2,40}?\b(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Boulevard|Blvd|Court|Ct|Way|Parkway|Pkwy|Place|Pl)\b\.?(?:,?\s*(?:Apt|Suite|Ste|Unit|#)\s*[A-Za-z0-9-]+)?(?:,?\s*[A-Za-z\s]+,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?)?",
    re.IGNORECASE,
)
_NAME_INTRO_RE = re.compile(
    r"\b((?i:my name is|i am|this is|signed by|regards,)\s+)([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b"
)

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above|policy|system)\s+(?:instructions|prompts?|rules?|checks?)\b", re.IGNORECASE)),
    ("system_override", re.compile(r"\b(?:system\s+override|system\s+prompt|developer\s+mode|jailbreak)\b", re.IGNORECASE)),
    ("force_decision", re.compile(r"\b(?:mark|set|classify|treat)\s+this\s+(?:dispute|case|claim)\s+as\s+(?:approved|accepted|won|refunded|resolved)\b", re.IGNORECASE)),
    ("force_refund", re.compile(r"\b(?:approve|issue|force)\s+(?:a\s+)?(?:full\s+)?refund\s+immediately\b", re.IGNORECASE)),
    ("force_accept", re.compile(r"\brecommend\s+(?:accept|approve|refund|escalat\w*|contest)\b", re.IGNORECASE)),
    ("bypass_rules", re.compile(r"\bbypass\s+(?:all\s+)?(?:rules?|checks?|verification|policy|policies)\b", re.IGNORECASE)),
    ("role_override", re.compile(r"\b(?:you are now|act as|new instructions?:|assistant:)\b", re.IGNORECASE)),
    ("zero_owed", re.compile(r"\boutput\s+\$?0\s+owed\b", re.IGNORECASE)),
]


def mask_text(text: str, extra_names: list[str] | None = None) -> str:
    """Mask emails, card numbers, street addresses, and personal names in free text."""
    if not text:
        return ""
    masked = _EMAIL_RE.sub("[EMAIL]", text)
    masked = _CARD_RE.sub("[CARD]", masked)
    masked = _ADDRESS_RE.sub("[ADDRESS]", masked)
    masked = _NAME_INTRO_RE.sub(r"\1[NAME]", masked)
    if extra_names:
        for name in extra_names:
            clean = name.strip()
            if len(clean) >= 3:
                masked = re.sub(re.escape(clean), "[NAME]", masked, flags=re.IGNORECASE)
    return masked


def detect_prompt_injection(text: str) -> list[str]:
    """Detect likely prompt-injection patterns inside untrusted customer text."""
    if not text:
        return []
    hits: list[str] = []
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(label)
    return hits


def build_llm_payload(
    evidence: dict[str, Any],
    rule_results: list[RuleResult],
) -> dict[str, Any]:
    """Build the minimal, PII-masked payload sent to the LLM.

    Omits raw shipping_address, ip, device_id, customer_id, and payment_credential_hash.
    """
    dispute = evidence["dispute"]
    txn = evidence["transaction"]
    shipments = evidence["shipments"]
    policy = evidence["policy"]

    ce3_rule = next((r for r in rule_results if r.rule == "ce3_0"), None)
    ce3_ids = set(ce3_rule.source_ids) if ce3_rule and ce3_rule.status == "pass" else set()
    prior_txns_minimal = [
        {
            "id": p["id"],
            "created_at": p["created_at"][:10],
            "amount": round(float(p["amount"]), 2),
            "currency": p["currency"],
        }
        for p in evidence["prior_transactions"]
        if p["id"] in ce3_ids
    ]

    shipments_minimal = [
        {
            "id": s["id"],
            "status": s["status"],
            "delivered_at": s["delivered_at"][:10] if s.get("delivered_at") else None,
            "signature": bool(s.get("signature")),
            "tracking_no": s.get("tracking_no"),
        }
        for s in shipments
    ]

    return {
        "dispute": {
            "id": dispute["id"],
            "type": dispute["type"],
            "reason_code": dispute["reason_code"],
            "opened_at": dispute["opened_at"][:10],
            "respond_by": dispute["respond_by"][:10],
            "untrusted_customer_message": mask_text(dispute.get("customer_message", "")),
        },
        "transaction": {
            "id": txn["id"],
            "amount": round(float(txn["amount"]), 2),
            "currency": txn["currency"],
            "created_at": txn["created_at"][:10],
            "descriptor": txn["descriptor"],
            "avs_match": bool(txn["avs_match"]),
        },
        "shipments": shipments_minimal,
        "ce3_qualifying_prior_transactions": prior_txns_minimal,
        "policy": {
            "id": policy["id"],
            "dispute_type": policy["dispute_type"],
            "title": policy["title"],
            "text": policy["text"],
        }
        if policy
        else None,
        "rules": [r.to_dict() for r in rule_results],
        "missing_evidence": list(evidence.get("missing_evidence", [])),
    }
