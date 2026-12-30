"""Single configuration file for settings and decision thresholds."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = "fake"
    llm_model: str = "gemini-2.5-flash"
    gemini_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    tabpfn_token: str = ""
    tabicl_model_path: str = ""

    database_path: str = "data/chargeback.db"
    api_base_url: str = "http://localhost:8000"
    merchant_descriptors: str = "ACME SHOP ONLINE,ACMESHOP*WEB"

    @property
    def descriptor_list(self) -> list[str]:
        return [d.strip() for d in self.merchant_descriptors.split(",") if d.strip()]

    @property
    def db_path(self) -> Path:
        return Path(self.database_path)


@dataclass(frozen=True)
class DecisionThresholds:
    """All rule and decision thresholds live in this single structure."""

    # Disputes strictly above this amount are escalated for senior review.
    high_amount_limit: float = 500.0

    # Win probability bands (used once Phase 5 ML model is enabled).
    prob_accept_below: float = 0.40
    prob_contest_above: float = 0.60

    # Simplified Visa CE 3.0 window (days before dispute opened_at).
    ce3_min_days: int = 120
    ce3_max_days: int = 365
    ce3_min_qualifying_txns: int = 2


THRESHOLDS = DecisionThresholds()

# Fixed reference timestamp for deterministic synthetic data generation.
REFERENCE_DATE = "2026-12-01T12:00:00Z"


def get_settings() -> Settings:
    return Settings()
