"""Pydantic v2 request and response schemas for chargeback-copilot API."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class DisputeSummary(BaseModel):
    id: str
    transaction_id: str
    type: Literal["fraud", "not_received"]
    reason_code: str
    opened_at: str
    respond_by: str
    status: str
    amount: float
    currency: str
    descriptor: str


class RuleResultSchema(BaseModel):
    rule: str
    status: Literal["pass", "fail", "not_applicable"]
    reason: str
    source_ids: list[str]
    required: bool


class ClaimSchema(BaseModel):
    text: str
    source_id: str
    values: list[str] = Field(default_factory=list)


class VerificationSchema(BaseModel):
    passed: bool
    blocked: bool
    errors: list[str]
    checked_ids: list[str]
    checked_amounts: list[str]
    checked_dates: list[str]


class DraftSchema(BaseModel):
    letter: str
    claims: list[ClaimSchema]
    missing_evidence: list[str]
    blocked: bool
    provider: str
    model: str
    latency_ms: float
    cost_usd: float


class DecisionSchema(BaseModel):
    action: Literal["CONTEST", "ACCEPT", "ESCALATE"]
    reasons: list[str]
    win_probability: float | None = None


class MLScoreSchema(BaseModel):
    probability: float
    label: str = "synthetic demo estimate"
    model_name: str
    top_reasons: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float = 0.0


class DisputeDetail(BaseModel):
    dispute: dict[str, Any]
    transaction: dict[str, Any]
    shipments: list[dict[str, Any]]
    policy: dict[str, Any] | None
    missing_evidence: list[str]
    masked_customer_message: str
    injection_flags: list[str]
    audit_events: list[dict[str, Any]] = Field(default_factory=list)


class AnalyzeRequest(BaseModel):
    as_of: str | None = None


class AnalyzeResponse(BaseModel):
    dispute_id: str
    evidence: dict[str, Any]
    masked_customer_message: str
    injection_flags: list[str]
    rules: list[RuleResultSchema]
    ml_score: MLScoreSchema | None = None
    draft: DraftSchema
    verification: VerificationSchema
    decision: DecisionSchema
    audit_head_hash: str | None = None


class ReviewRequest(BaseModel):
    action: Literal["approve", "edit", "reject"]
    reviewer: str = "reviewer"
    edited_letter: str | None = None
    edited_claims: list[ClaimSchema] | None = None
    notes: str = ""
    as_of: str | None = None


class ReviewResponse(BaseModel):
    dispute_id: str
    action: Literal["approve", "edit", "reject"]
    status: str
    reviewer: str
    verification: VerificationSchema | None = None
    audit_head_hash: str


class AuditVerifyResponse(BaseModel):
    valid: bool
    total_rows: int
    broken_at_id: int | None = None
    reason: str | None = None
