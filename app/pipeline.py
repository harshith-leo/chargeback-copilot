"""End-to-end dispute analysis pipeline shared by FastAPI, tests, and eval harness."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.config import get_settings
from core.decision import decide
from core.evidence import gather_evidence
from core.masking import build_llm_payload, detect_prompt_injection, mask_text
from core.rules import evaluate_all_rules, parse_iso
from core.verify import verify_draft
from llm.client import LLMClient, get_llm_client


def _resolve_as_of(as_of: datetime | str | None) -> datetime:
    if isinstance(as_of, datetime):
        return as_of if as_of.tzinfo else as_of.replace(tzinfo=timezone.utc)
    if isinstance(as_of, str) and as_of.strip():
        return parse_iso(as_of.strip())
    return datetime.now(timezone.utc)


def analyze_dispute(
    db_path: str | Path,
    dispute_id: str,
    llm_client: LLMClient | None = None,
    as_of: datetime | str | None = None,
    allowed_descriptors: list[str] | None = None,
    ml_scorer: Any | None = None,
) -> dict[str, Any] | None:
    """Run evidence gathering, masking, injection check, rules, drafting, verification, and decision."""
    evidence = gather_evidence(db_path, dispute_id)
    if evidence is None:
        return None

    settings = get_settings()
    descriptors = allowed_descriptors if allowed_descriptors is not None else settings.descriptor_list
    client = llm_client or get_llm_client(settings)
    eval_dt = _resolve_as_of(as_of)

    dispute = evidence["dispute"]
    txn = evidence["transaction"]
    customer_message = dispute.get("customer_message", "")
    masked_msg = mask_text(customer_message)
    injection_flags = detect_prompt_injection(customer_message)

    rule_results = evaluate_all_rules(
        dispute=dispute,
        transaction=txn,
        shipments=evidence["shipments"],
        prior_transactions=evidence["prior_transactions"],
        disputed_transaction_ids=evidence["disputed_transaction_ids"],
        as_of=eval_dt,
        allowed_descriptors=descriptors,
    )

    payload = build_llm_payload(evidence, rule_results)
    llm_resp = client.generate_draft(payload)

    verification = verify_draft(
        letter=llm_resp.letter,
        claims=llm_resp.claims,
        evidence=evidence,
        rule_results=rule_results,
    )

    # Combine deterministic missing evidence with any missing items reported by LLM
    combined_missing = list(dict.fromkeys([*evidence["missing_evidence"], *llm_resp.missing_evidence]))

    win_prob: float | None = None
    ml_score_dict: dict[str, Any] | None = None
    if ml_scorer is not None:
        ml_score_dict = ml_scorer(evidence, rule_results, as_of=eval_dt)
        if ml_score_dict is not None:
            win_prob = float(ml_score_dict["probability"])

    decision = decide(
        amount=float(txn["amount"]),
        rule_results=rule_results,
        missing_evidence=combined_missing,
        injection_suspected=bool(injection_flags),
        verification_passed=verification.passed,
        win_probability=win_prob,
    )

    blocked = verification.blocked
    safe_letter = (
        "[DRAFT BLOCKED: citation or value verification failed. Manual review required.]"
        if blocked
        else llm_resp.letter
    )

    return {
        "dispute_id": dispute_id,
        "evidence": {
            "dispute": dispute,
            "transaction": txn,
            "shipments": evidence["shipments"],
            "policy": evidence["policy"],
            "missing_evidence": evidence["missing_evidence"],
        },
        "masked_customer_message": masked_msg,
        "injection_flags": injection_flags,
        "rules": [r.to_dict() for r in rule_results],
        "ml_score": ml_score_dict,
        "draft": {
            "letter": safe_letter,
            "claims": llm_resp.claims,
            "missing_evidence": llm_resp.missing_evidence,
            "blocked": blocked,
            "provider": llm_resp.provider,
            "model": llm_resp.model,
            "latency_ms": round(llm_resp.latency_ms, 2),
            "cost_usd": round(llm_resp.cost_usd, 6),
        },
        "verification": verification.to_dict(),
        "decision": decision.to_dict(),
        "audit_head_hash": None,
    }
