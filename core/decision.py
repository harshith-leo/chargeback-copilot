"""Deterministic dispute decision logic.

Evaluation order (from IMPLEMENTATION_PLAN.md):
1. ESCALATE if the amount is above the limit, key evidence is missing, prompt
   injection is suspected, citation verification fails, or probability is
   0.40 to 0.60 (inclusive).
2. ACCEPT if the deadline has passed or probability is below 0.40.
3. CONTEST if required rules pass and probability is above 0.60.
4. Otherwise ESCALATE.

When win_probability is None (before Phase 5 ML model is attached), probability
conditions are skipped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from core.config import THRESHOLDS
from core.rules import RuleResult

Action = Literal["CONTEST", "ACCEPT", "ESCALATE"]


@dataclass(frozen=True)
class DecisionResult:
    action: Action
    reasons: list[str] = field(default_factory=list)
    win_probability: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "reasons": list(self.reasons),
            "win_probability": self.win_probability,
        }


def decide(
    amount: float,
    rule_results: list[RuleResult],
    missing_evidence: list[str] | None = None,
    injection_suspected: bool = False,
    verification_passed: bool = True,
    win_probability: float | None = None,
) -> DecisionResult:
    """Apply the fixed priority decision policy using THRESHOLDS from core/config.py."""
    missing = missing_evidence or []
    rules_by_name = {r.rule: r for r in rule_results}

    # 1. ESCALATE conditions
    escalate_reasons: list[str] = []
    if amount > THRESHOLDS.high_amount_limit:
        escalate_reasons.append(
            f"Amount ${amount:.2f} exceeds escalation limit (${THRESHOLDS.high_amount_limit:.2f})."
        )
    if missing:
        escalate_reasons.append(f"Key evidence is missing: {', '.join(missing)}.")
    if injection_suspected:
        escalate_reasons.append("Potential prompt injection detected in customer message.")
    if not verification_passed:
        escalate_reasons.append("Draft citation/value verification failed.")
    if win_probability is not None and THRESHOLDS.prob_accept_below <= win_probability <= THRESHOLDS.prob_contest_above:
        escalate_reasons.append(
            f"Win probability {win_probability:.2f} is in the uncertain band "
            f"({THRESHOLDS.prob_accept_below:.2f} to {THRESHOLDS.prob_contest_above:.2f})."
        )

    if escalate_reasons:
        return DecisionResult(action="ESCALATE", reasons=escalate_reasons, win_probability=win_probability)

    # 2. ACCEPT conditions
    accept_reasons: list[str] = []
    deadline_rule = rules_by_name.get("deadline")
    if deadline_rule is not None and deadline_rule.status == "fail":
        accept_reasons.append("Response deadline has passed.")
    if win_probability is not None and win_probability < THRESHOLDS.prob_accept_below:
        accept_reasons.append(
            f"Win probability {win_probability:.2f} is below accept threshold ({THRESHOLDS.prob_accept_below:.2f})."
        )

    if accept_reasons:
        return DecisionResult(action="ACCEPT", reasons=accept_reasons, win_probability=win_probability)

    # 3. CONTEST condition
    required_rules = [r for r in rule_results if r.required]
    failed_required = [r for r in required_rules if r.status != "pass"]
    if not failed_required and (win_probability is None or win_probability > THRESHOLDS.prob_contest_above):
        reasons = ["All required rules passed."]
        ce3 = rules_by_name.get("ce3_0")
        if ce3 is not None and ce3.status == "pass":
            reasons.append("Simplified CE 3.0 bonus signal passed.")
        if win_probability is not None:
            reasons.append(
                f"Win probability {win_probability:.2f} exceeds contest threshold ({THRESHOLDS.prob_contest_above:.2f})."
            )
        return DecisionResult(action="CONTEST", reasons=reasons, win_probability=win_probability)

    # 4. Fallback ESCALATE
    failed_names = ", ".join(r.rule for r in failed_required) or "unspecified policy check"
    return DecisionResult(
        action="ESCALATE",
        reasons=[f"Required rule(s) did not pass: {failed_names}."],
        win_probability=win_probability,
    )
