"""Deterministic verification of cited IDs, amounts, and dates in LLM drafts and reviewer edits."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from core.rules import RuleResult

_ID_RE = re.compile(r"\b(?:TXN|SHIP|DSP|POL)-[A-Za-z0-9_-]+\b")
_AMOUNT_RE = re.compile(r"(?:\$\s*|USD\s+)(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)")
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_US_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    blocked: bool
    errors: list[str] = field(default_factory=list)
    checked_ids: list[str] = field(default_factory=list)
    checked_amounts: list[str] = field(default_factory=list)
    checked_dates: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "blocked": self.blocked,
            "errors": list(self.errors),
            "checked_ids": list(self.checked_ids),
            "checked_amounts": list(self.checked_amounts),
            "checked_dates": list(self.checked_dates),
        }


def _round_amt(val: float | int | str) -> str:
    return f"{float(str(val).replace(',', '').replace('$', '').strip()):.2f}"


def _extract_amounts(text: str) -> list[str]:
    found: list[str] = []
    for raw in _AMOUNT_RE.findall(text):
        try:
            found.append(_round_amt(raw))
        except ValueError:
            found.append(raw)
    return found


def _extract_dates(text: str) -> list[str]:
    dates = list(_ISO_DATE_RE.findall(text))
    for mm, dd, yyyy in _US_DATE_RE.findall(text):
        dates.append(f"{yyyy}-{int(mm):02d}-{int(dd):02d}")
    return dates


def _build_allowed_maps(
    evidence: dict[str, Any],
    rule_results: list[RuleResult],
) -> tuple[set[str], set[str], set[str], dict[str, set[str]], dict[str, set[str]]]:
    """Return allowed IDs, amounts, dates, and per-source allowed amounts/dates."""
    dispute = evidence["dispute"]
    txn = evidence["transaction"]
    shipments = evidence["shipments"]
    policy = evidence.get("policy")

    ce3_rule = next((r for r in rule_results if r.rule == "ce3_0"), None)
    ce3_ids = set(ce3_rule.source_ids) if ce3_rule and ce3_rule.status == "pass" else set()

    allowed_ids: set[str] = {dispute["id"], txn["id"]}
    allowed_amounts: set[str] = set()
    allowed_dates: set[str] = set()
    source_amounts: dict[str, set[str]] = {}
    source_dates: dict[str, set[str]] = {}

    def add_dates(sid: str, *timestamps: str | None) -> None:
        source_dates.setdefault(sid, set())
        for ts in timestamps:
            if ts:
                day = ts[:10]
                allowed_dates.add(day)
                source_dates[sid].add(day)

    def add_amounts(sid: str, *amounts: float | int | None) -> None:
        source_amounts.setdefault(sid, set())
        for amt in amounts:
            if amt is not None:
                norm = _round_amt(amt)
                allowed_amounts.add(norm)
                source_amounts[sid].add(norm)

    add_dates(dispute["id"], dispute.get("opened_at"), dispute.get("respond_by"))
    add_amounts(txn["id"], txn.get("amount"))
    add_dates(txn["id"], txn.get("created_at"))

    for ship in shipments:
        sid = ship["id"]
        allowed_ids.add(sid)
        add_dates(sid, ship.get("delivered_at"))

    for prior in evidence.get("prior_transactions", []):
        if prior["id"] in ce3_ids:
            pid = prior["id"]
            allowed_ids.add(pid)
            add_amounts(pid, prior.get("amount"))
            add_dates(pid, prior.get("created_at"))

    if policy:
        allowed_ids.add(policy["id"])

    return allowed_ids, allowed_amounts, allowed_dates, source_amounts, source_dates


def verify_draft(
    letter: str,
    claims: list[dict[str, Any]],
    evidence: dict[str, Any],
    rule_results: list[RuleResult],
) -> VerificationResult:
    """Verify every cited ID, amount, and date in both claims and letter text."""
    allowed_ids, allowed_amounts, allowed_dates, source_amounts, source_dates = _build_allowed_maps(
        evidence, rule_results
    )

    errors: list[str] = []
    checked_ids: set[str] = set()
    checked_amounts: set[str] = set()
    checked_dates: set[str] = set()

    # 1. Verify structured claims
    for idx, claim in enumerate(claims):
        source_id = str(claim.get("source_id", "")).strip()
        claim_text = str(claim.get("text", ""))
        values = claim.get("values") or []

        if not source_id:
            errors.append(f"Claim #{idx + 1} is missing a source_id.")
        else:
            checked_ids.add(source_id)
            if source_id not in allowed_ids:
                errors.append(f"Claim #{idx + 1} cites invalid source_id '{source_id}' (not in this case).")

        # Check any inline IDs mentioned in claim text
        for inline_id in _ID_RE.findall(claim_text):
            checked_ids.add(inline_id)
            if inline_id not in allowed_ids:
                errors.append(f"Claim #{idx + 1} text references invalid ID '{inline_id}'.")

        # Check inline amounts and dates in claim text
        for amt in _extract_amounts(claim_text):
            checked_amounts.add(amt)
            if amt not in allowed_amounts:
                errors.append(f"Claim #{idx + 1} text contains unverified amount '${amt}'.")
        for dt in _extract_dates(claim_text):
            checked_dates.add(dt)
            if dt not in allowed_dates:
                errors.append(f"Claim #{idx + 1} text contains unverified date '{dt}'.")

        # Check structured values against the cited source record
        for val in values:
            sval = str(val).strip()
            if not sval:
                continue
            # Check if value looks like an ID
            if _ID_RE.fullmatch(sval):
                checked_ids.add(sval)
                if sval not in allowed_ids:
                    errors.append(f"Claim #{idx + 1} value references invalid ID '{sval}'.")
                continue
            # Check if value looks like a date
            iso_match = _ISO_DATE_RE.fullmatch(sval)
            us_match = _US_DATE_RE.fullmatch(sval)
            if iso_match or us_match:
                norm_dt = (
                    iso_match.group(1)
                    if iso_match
                    else f"{us_match.group(3)}-{int(us_match.group(1)):02d}-{int(us_match.group(2)):02d}"
                )
                checked_dates.add(norm_dt)
                if norm_dt not in allowed_dates:
                    errors.append(f"Claim #{idx + 1} value contains unverified date '{norm_dt}'.")
                elif source_id in allowed_ids and norm_dt not in source_dates.get(source_id, set()):
                    errors.append(
                        f"Claim #{idx + 1} date '{norm_dt}' does not match cited source '{source_id}'."
                    )
                continue
            # Check if value looks like a currency/numeric amount
            cleaned = sval.replace("$", "").replace("USD", "").replace(",", "").strip()
            try:
                norm_amt = _round_amt(cleaned)
                checked_amounts.add(norm_amt)
                if norm_amt not in allowed_amounts:
                    errors.append(f"Claim #{idx + 1} value contains unverified amount '${norm_amt}'.")
                elif source_id in allowed_ids and norm_amt not in source_amounts.get(source_id, set()):
                    errors.append(
                        f"Claim #{idx + 1} amount '${norm_amt}' does not match cited source '{source_id}'."
                    )
            except ValueError:
                # Non-numeric string values (e.g., tracking number, status) are ignored here.
                pass

    # 2. Verify every ID, amount, and date appearing anywhere in the letter prose
    for inline_id in _ID_RE.findall(letter or ""):
        checked_ids.add(inline_id)
        if inline_id not in allowed_ids:
            errors.append(f"Letter text cites invalid ID '{inline_id}' (not in this case).")

    for amt in _extract_amounts(letter or ""):
        checked_amounts.add(amt)
        if amt not in allowed_amounts:
            errors.append(f"Letter text contains unverified amount '${amt}'.")

    for dt in _extract_dates(letter or ""):
        checked_dates.add(dt)
        if dt not in allowed_dates:
            errors.append(f"Letter text contains unverified date '{dt}'.")

    passed = len(errors) == 0
    return VerificationResult(
        passed=passed,
        blocked=not passed,
        errors=errors,
        checked_ids=sorted(checked_ids),
        checked_amounts=sorted(checked_amounts),
        checked_dates=sorted(checked_dates),
    )
