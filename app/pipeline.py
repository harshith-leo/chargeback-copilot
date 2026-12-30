"""End-to-end dispute analysis and review pipeline shared by FastAPI, tests, and eval harness."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.audit import append_event
from core.config import get_settings
from core.db import get_connection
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


def _update_dispute_status(db_path: str | Path, dispute_id: str, status: str) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute("UPDATE disputes SET status = ? WHERE id = ?", (status, dispute_id))
        conn.commit()
    finally:
        conn.close()


def analyze_dispute(
    db_path: str | Path,
    dispute_id: str,
    llm_client: LLMClient | None = None,
    as_of: datetime | str | None = None,
    allowed_descriptors: list[str] | None = None,
    ml_scorer: Any | None = None,
    record_audit: bool = True,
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

    audit_head_hash: str | None = None
    if record_audit:
        entry = append_event(
            db_path,
            dispute_id,
            "evidence_gathered",
            {
                "transaction_id": txn["id"],
                "shipment_ids": [s["id"] for s in evidence["shipments"]],
                "policy_id": evidence["policy"]["id"] if evidence["policy"] else None,
                "missing_evidence": evidence["missing_evidence"],
                "injection_flags": injection_flags,
            },
        )
        audit_head_hash = entry["hash"]

    rule_results = evaluate_all_rules(
        dispute=dispute,
        transaction=txn,
        shipments=evidence["shipments"],
        prior_transactions=evidence["prior_transactions"],
        disputed_transaction_ids=evidence["disputed_transaction_ids"],
        as_of=eval_dt,
        allowed_descriptors=descriptors,
    )

    if record_audit:
        entry = append_event(
            db_path,
            dispute_id,
            "rules_evaluated",
            {"rules": [r.to_dict() for r in rule_results]},
        )
        audit_head_hash = entry["hash"]

    payload = build_llm_payload(evidence, rule_results)
    llm_resp = client.generate_draft(payload)

    if record_audit:
        entry = append_event(
            db_path,
            dispute_id,
            "draft_generated",
            {
                "provider": llm_resp.provider,
                "model": llm_resp.model,
                "claim_count": len(llm_resp.claims),
                "latency_ms": round(llm_resp.latency_ms, 2),
            },
        )
        audit_head_hash = entry["hash"]

    verification = verify_draft(
        letter=llm_resp.letter,
        claims=llm_resp.claims,
        evidence=evidence,
        rule_results=rule_results,
    )

    if record_audit:
        entry = append_event(
            db_path,
            dispute_id,
            "draft_verified" if verification.passed else "draft_blocked",
            verification.to_dict(),
        )
        audit_head_hash = entry["hash"]

    combined_missing = list(dict.fromkeys([*evidence["missing_evidence"], *llm_resp.missing_evidence]))

    win_prob: float | None = None
    ml_score_dict: dict[str, Any] | None = None
    if ml_scorer is not None:
        ml_score_dict = ml_scorer(evidence, rule_results, as_of=eval_dt)
        if ml_score_dict is not None:
            win_prob = float(ml_score_dict["probability"])
            if record_audit:
                entry = append_event(db_path, dispute_id, "ml_scored", ml_score_dict)
                audit_head_hash = entry["hash"]

    decision = decide(
        amount=float(txn["amount"]),
        rule_results=rule_results,
        missing_evidence=combined_missing,
        injection_suspected=bool(injection_flags),
        verification_passed=verification.passed,
        win_probability=win_prob,
    )

    if record_audit:
        entry = append_event(
            db_path,
            dispute_id,
            "decision_made",
            decision.to_dict(),
        )
        audit_head_hash = entry["hash"]
        _update_dispute_status(db_path, dispute_id, "analyzed")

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
        "audit_head_hash": audit_head_hash,
    }


def review_dispute(
    db_path: str | Path,
    dispute_id: str,
    action: str,
    reviewer: str = "reviewer",
    edited_letter: str | None = None,
    edited_claims: list[dict[str, Any]] | None = None,
    notes: str = "",
    as_of: datetime | str | None = None,
    allowed_descriptors: list[str] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Apply a human reviewer decision (approve, edit, reject) and log to the audit chain.

    Returns (ok, payload). For action='edit', ok is False if re-verification fails.
    """
    evidence = gather_evidence(db_path, dispute_id)
    if evidence is None:
        return False, {"error": "not_found", "detail": f"Dispute '{dispute_id}' not found."}

    settings = get_settings()
    descriptors = allowed_descriptors if allowed_descriptors is not None else settings.descriptor_list
    eval_dt = _resolve_as_of(as_of)

    if action == "approve":
        entry = append_event(
            db_path,
            dispute_id,
            "review_approved",
            {"reviewer": reviewer, "notes": notes},
        )
        _update_dispute_status(db_path, dispute_id, "approved")
        return True, {
            "dispute_id": dispute_id,
            "action": "approve",
            "status": "approved",
            "reviewer": reviewer,
            "verification": None,
            "audit_head_hash": entry["hash"],
        }

    if action == "reject":
        entry = append_event(
            db_path,
            dispute_id,
            "review_rejected",
            {"reviewer": reviewer, "notes": notes},
        )
        _update_dispute_status(db_path, dispute_id, "rejected")
        return True, {
            "dispute_id": dispute_id,
            "action": "reject",
            "status": "rejected",
            "reviewer": reviewer,
            "verification": None,
            "audit_head_hash": entry["hash"],
        }

    if action == "edit":
        if edited_letter is None or not edited_letter.strip():
            return False, {"error": "bad_request", "detail": "edited_letter is required when action is 'edit'."}

        rule_results = evaluate_all_rules(
            dispute=evidence["dispute"],
            transaction=evidence["transaction"],
            shipments=evidence["shipments"],
            prior_transactions=evidence["prior_transactions"],
            disputed_transaction_ids=evidence["disputed_transaction_ids"],
            as_of=eval_dt,
            allowed_descriptors=descriptors,
        )
        verification = verify_draft(
            letter=edited_letter,
            claims=edited_claims or [],
            evidence=evidence,
            rule_results=rule_results,
        )
        if not verification.passed:
            entry = append_event(
                db_path,
                dispute_id,
                "review_edit_blocked",
                {"reviewer": reviewer, "notes": notes, "verification": verification.to_dict()},
            )
            return False, {
                "error": "verification_failed",
                "detail": "Edited draft failed citation/value verification.",
                "verification": verification.to_dict(),
                "audit_head_hash": entry["hash"],
            }

        entry = append_event(
            db_path,
            dispute_id,
            "review_edited_and_approved",
            {
                "reviewer": reviewer,
                "notes": notes,
                "edited_letter_chars": len(edited_letter),
                "verification": verification.to_dict(),
            },
        )
        _update_dispute_status(db_path, dispute_id, "approved")
        return True, {
            "dispute_id": dispute_id,
            "action": "edit",
            "status": "approved",
            "reviewer": reviewer,
            "verification": verification.to_dict(),
            "audit_head_hash": entry["hash"],
        }

    return False, {"error": "bad_request", "detail": f"Unsupported review action '{action}'."}
