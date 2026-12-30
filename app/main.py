"""FastAPI application for chargeback-copilot."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from app.pipeline import analyze_dispute, review_dispute
from app.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    AuditVerifyResponse,
    DisputeDetail,
    DisputeSummary,
    ReviewRequest,
    ReviewResponse,
)
from core.audit import get_events_for_dispute, verify_audit_log
from core.config import get_settings
from core.evidence import gather_evidence, list_disputes
from core.masking import detect_prompt_injection, mask_text
from llm.client import LLMClient, get_llm_client
from ml.predict import load_default_scorer


def create_app(
    db_path: str | None = None,
    llm_client: LLMClient | None = None,
    ml_scorer: Any | None = None,
    enable_ml: bool = True,
) -> FastAPI:
    app = FastAPI(
        title="chargeback-copilot",
        version="0.5.0",
        description="Synthetic payment dispute review assistant (never submits to a bank).",
    )
    app.state.db_path = db_path
    app.state.llm_client = llm_client
    app.state.ml_scorer = ml_scorer
    app.state.enable_ml = enable_ml
    app.state._default_scorer_loaded = False
    app.state._default_scorer = None

    def _db_path() -> str:
        return app.state.db_path or str(get_settings().db_path)

    def _llm() -> LLMClient:
        return app.state.llm_client or get_llm_client()

    def _scorer() -> Any | None:
        if not app.state.enable_ml:
            return None
        if app.state.ml_scorer is not None:
            return app.state.ml_scorer
        if not app.state._default_scorer_loaded:
            app.state._default_scorer = load_default_scorer()
            app.state._default_scorer_loaded = True
        return app.state._default_scorer

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/disputes", response_model=list[DisputeSummary])
    def get_disputes() -> list[dict]:
        return list_disputes(_db_path())

    @app.get("/disputes/{dispute_id}", response_model=DisputeDetail)
    def get_dispute(dispute_id: str) -> dict:
        ev = gather_evidence(_db_path(), dispute_id)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"Dispute '{dispute_id}' not found.")
        msg = ev["dispute"].get("customer_message", "")
        return {
            "dispute": ev["dispute"],
            "transaction": ev["transaction"],
            "shipments": ev["shipments"],
            "policy": ev["policy"],
            "missing_evidence": ev["missing_evidence"],
            "masked_customer_message": mask_text(msg),
            "injection_flags": detect_prompt_injection(msg),
            "audit_events": get_events_for_dispute(_db_path(), dispute_id),
        }

    @app.post("/disputes/{dispute_id}/analyze", response_model=AnalyzeResponse)
    def post_analyze(dispute_id: str, body: AnalyzeRequest | None = None) -> dict:
        as_of = body.as_of if body else None
        result = analyze_dispute(
            db_path=_db_path(),
            dispute_id=dispute_id,
            llm_client=_llm(),
            as_of=as_of,
            ml_scorer=_scorer(),
            record_audit=True,
        )
        if result is None:
            raise HTTPException(status_code=404, detail=f"Dispute '{dispute_id}' not found.")
        return result

    @app.post("/disputes/{dispute_id}/review", response_model=ReviewResponse)
    def post_review(dispute_id: str, body: ReviewRequest) -> Any:
        claims = [c.model_dump() for c in body.edited_claims] if body.edited_claims else None
        ok, payload = review_dispute(
            db_path=_db_path(),
            dispute_id=dispute_id,
            action=body.action,
            reviewer=body.reviewer,
            edited_letter=body.edited_letter,
            edited_claims=claims,
            notes=body.notes,
            as_of=body.as_of,
        )
        if not ok:
            err = payload.get("error")
            if err == "not_found":
                raise HTTPException(status_code=404, detail=payload["detail"])
            if err == "verification_failed":
                return JSONResponse(status_code=422, content=payload)
            raise HTTPException(status_code=400, detail=payload.get("detail", "Invalid review request."))
        return payload

    @app.get("/audit/verify", response_model=AuditVerifyResponse)
    def get_audit_verify() -> dict:
        return verify_audit_log(_db_path())

    return app


app = create_app()
