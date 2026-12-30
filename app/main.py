"""FastAPI application for chargeback-copilot."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from app.pipeline import analyze_dispute
from app.schemas import AnalyzeRequest, AnalyzeResponse, DisputeDetail, DisputeSummary
from core.config import get_settings
from core.evidence import gather_evidence, list_disputes
from core.masking import detect_prompt_injection, mask_text
from llm.client import LLMClient, get_llm_client


def create_app(
    db_path: str | None = None,
    llm_client: LLMClient | None = None,
) -> FastAPI:
    app = FastAPI(
        title="chargeback-copilot",
        version="0.3.0",
        description="Synthetic payment dispute review assistant (never submits to a bank).",
    )
    app.state.db_path = db_path
    app.state.llm_client = llm_client

    def _db_path() -> str:
        return app.state.db_path or str(get_settings().db_path)

    def _llm() -> LLMClient:
        return app.state.llm_client or get_llm_client()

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
            "audit_events": [],
        }

    @app.post("/disputes/{dispute_id}/analyze", response_model=AnalyzeResponse)
    def post_analyze(dispute_id: str, body: AnalyzeRequest | None = None) -> dict:
        as_of = body.as_of if body else None
        result = analyze_dispute(
            db_path=_db_path(),
            dispute_id=dispute_id,
            llm_client=_llm(),
            as_of=as_of,
        )
        if result is None:
            raise HTTPException(status_code=404, detail=f"Dispute '{dispute_id}' not found.")
        return result

    return app


app = create_app()
