"""Unified LLM client interface supporting fake (offline), Gemini, and Ollama providers."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import httpx

from core.config import Settings, get_settings
from llm.prompts import SYSTEM_PROMPT, build_draft_prompt


@dataclass(frozen=True)
class LLMResponse:
    letter: str
    claims: list[dict[str, Any]] = field(default_factory=list)
    missing_evidence: list[str] = field(default_factory=list)
    raw_text: str = ""
    provider: str = "fake"
    model: str = "fake-v1"
    latency_ms: float = 0.0
    cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "letter": self.letter,
            "claims": list(self.claims),
            "missing_evidence": list(self.missing_evidence),
            "provider": self.provider,
            "model": self.model,
            "latency_ms": round(self.latency_ms, 2),
            "cost_usd": round(self.cost_usd, 6),
        }


def _parse_json_response(raw_text: str) -> tuple[str, list[dict[str, Any]], list[str]]:
    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError("LLM response JSON must be an object.")
    letter = str(data.get("letter", ""))
    claims = data.get("claims", [])
    missing = data.get("missing_evidence", [])
    if not isinstance(claims, list) or not isinstance(missing, list):
        raise ValueError("claims and missing_evidence must be JSON arrays.")
    return letter, claims, [str(m) for m in missing]


class LLMClient(ABC):
    @abstractmethod
    def generate_draft(self, payload: dict[str, Any]) -> LLMResponse:
        """Generate a structured draft JSON response from a minimal, masked payload."""


class FakeLLMClient(LLMClient):
    """Deterministic offline LLM client used in tests, evals, and no-key demos."""

    def __init__(
        self,
        override_response: dict[str, Any] | None = None,
        model: str = "fake-v1",
    ) -> None:
        self.override_response = override_response
        self.model = model
        self.last_payload: dict[str, Any] | None = None
        self.last_prompt: str | None = None

    def generate_draft(self, payload: dict[str, Any]) -> LLMResponse:
        start = time.perf_counter()
        self.last_payload = payload
        self.last_prompt = build_draft_prompt(payload)

        if self.override_response is not None:
            raw = json.dumps(self.override_response)
            letter, claims, missing = _parse_json_response(raw)
            return LLMResponse(
                letter=letter,
                claims=claims,
                missing_evidence=missing,
                raw_text=raw,
                provider="fake",
                model=self.model,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                cost_usd=0.0,
            )

        dispute = payload["dispute"]
        txn = payload["transaction"]
        shipments = payload.get("shipments", [])
        ce3_txns = payload.get("ce3_qualifying_prior_transactions", [])
        policy = payload.get("policy")
        missing = list(payload.get("missing_evidence", []))

        amt_str = f"${txn['amount']:.2f}"
        claims: list[dict[str, Any]] = [
            {
                "text": (
                    f"Dispute {dispute['id']} (reason code {dispute['reason_code']}) was opened on "
                    f"{dispute['opened_at']} with response deadline {dispute['respond_by']}."
                ),
                "source_id": dispute["id"],
                "values": [dispute["opened_at"], dispute["respond_by"]],
            },
            {
                "text": (
                    f"Transaction {txn['id']} for {amt_str} was placed on {txn['created_at']} "
                    f"under billing descriptor '{txn['descriptor']}'."
                ),
                "source_id": txn["id"],
                "values": [amt_str, txn["created_at"]],
            },
        ]

        paragraphs = [
            f"Re: Dispute {dispute['id']} (Reason Code {dispute['reason_code']}) - Transaction {txn['id']}",
            "",
            (
                f"We submit this evidence review draft regarding transaction {txn['id']} in the amount of "
                f"{amt_str} dated {txn['created_at']}. The dispute was opened on {dispute['opened_at']} "
                f"and carries a response deadline of {dispute['respond_by']}."
            ),
        ]

        delivered = [s for s in shipments if s.get("status") == "delivered" and s.get("delivered_at") and s.get("tracking_no")]
        if delivered:
            best = delivered[0]
            sig_phrase = "with signature confirmation" if best.get("signature") else "without signature confirmation"
            claims.append(
                {
                    "text": (
                        f"Shipment {best['id']} confirms delivery on {best['delivered_at']} "
                        f"(tracking {best['tracking_no']}, {sig_phrase})."
                    ),
                    "source_id": best["id"],
                    "values": [best["delivered_at"], str(best["tracking_no"])],
                }
            )
            paragraphs.append(
                f"Carrier records ({best['id']}) confirm delivery on {best['delivered_at']} "
                f"under tracking {best['tracking_no']} ({sig_phrase})."
            )
        elif shipments:
            s = shipments[0]
            claims.append(
                {
                    "text": f"Shipment {s['id']} currently has status '{s['status']}'.",
                    "source_id": s["id"],
                    "values": [str(s["status"])],
                }
            )
            paragraphs.append(f"Shipment record {s['id']} currently shows status '{s['status']}'.")
        else:
            paragraphs.append("No shipment record is attached to this transaction.")

        if ce3_txns:
            ce3_parts = []
            for p in ce3_txns:
                p_amt = f"${p['amount']:.2f}"
                claims.append(
                    {
                        "text": f"Prior undisputed transaction {p['id']} for {p_amt} occurred on {p['created_at']}.",
                        "source_id": p["id"],
                        "values": [p_amt, p["created_at"]],
                    }
                )
                ce3_parts.append(f"{p['id']} ({p_amt} on {p['created_at']})")
            paragraphs.append(
                "Simplified CE 3.0 merchant-history check identified prior undisputed transactions: "
                + ", ".join(ce3_parts)
                + "."
            )

        if policy:
            claims.append(
                {
                    "text": f"Reviewed under internal policy {policy['id']} ({policy['title']}).",
                    "source_id": policy["id"],
                    "values": [],
                }
            )
            paragraphs.append(f"Policy reference: {policy['id']} ({policy['title']}).")

        paragraphs.append("")
        paragraphs.append("This draft is prepared for human reviewer approval only and has not been submitted.")

        letter = "\n".join(paragraphs)
        raw = json.dumps({"letter": letter, "claims": claims, "missing_evidence": missing})
        return LLMResponse(
            letter=letter,
            claims=claims,
            missing_evidence=missing,
            raw_text=raw,
            provider="fake",
            model=self.model,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            cost_usd=0.0,
        )


class GeminiLLMClient(LLMClient):
    """Gemini provider backed by the official google-genai SDK."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=api_key)
        self._types = types
        self.model = model

    def generate_draft(self, payload: dict[str, Any]) -> LLMResponse:
        start = time.perf_counter()
        prompt = build_draft_prompt(payload)
        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=self._types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        raw_text = response.text or "{}"
        letter, claims, missing = _parse_json_response(raw_text)
        # Rough estimate placeholder; replace with billing usage if needed
        est_cost = 0.0005
        return LLMResponse(
            letter=letter,
            claims=claims,
            missing_evidence=missing,
            raw_text=raw_text,
            provider="gemini",
            model=self.model,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            cost_usd=est_cost,
        )


class OllamaLLMClient(LLMClient):
    """Ollama local LLM provider."""

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.1") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate_draft(self, payload: dict[str, Any]) -> LLMResponse:
        start = time.perf_counter()
        prompt = build_draft_prompt(payload)
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "format": "json",
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                },
            )
            resp.raise_for_status()
            data = resp.json()
        raw_text = data.get("message", {}).get("content", "{}")
        letter, claims, missing = _parse_json_response(raw_text)
        return LLMResponse(
            letter=letter,
            claims=claims,
            missing_evidence=missing,
            raw_text=raw_text,
            provider="ollama",
            model=self.model,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            cost_usd=0.0,
        )


def get_llm_client(settings: Settings | None = None) -> LLMClient:
    cfg = settings or get_settings()
    provider = cfg.llm_provider.strip().lower()
    if provider == "fake":
        return FakeLLMClient(model=cfg.llm_model or "fake-v1")
    if provider == "gemini":
        return GeminiLLMClient(api_key=cfg.gemini_api_key, model=cfg.llm_model)
    if provider == "ollama":
        return OllamaLLMClient(base_url=cfg.ollama_base_url, model=cfg.llm_model)
    raise ValueError(f"Unsupported LLM_PROVIDER '{cfg.llm_provider}'. Expected 'fake', 'gemini', or 'ollama'.")
