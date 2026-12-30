"""Inference wrapper returning calibrated win probability and top 3 SHAP reasons."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import shap

from core.rules import RuleResult
from ml.features import FEATURE_COLUMNS, FEATURE_LABELS, extract_case_features
from ml.train import DEFAULT_ARTIFACTS_DIR


class DisputeScorer:
    """Scores disputes using the chosen trained model and explains via tree SHAP."""

    def __init__(self, artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        meta_path = self.artifacts_dir / "model_meta.json"
        model_path = self.artifacts_dir / "chosen_model.joblib"
        xgb_path = self.artifacts_dir / "xgb_shap_model.joblib"

        if not meta_path.exists() or not model_path.exists():
            raise FileNotFoundError(
                f"ML artifacts not found in {self.artifacts_dir}. Run `python -m ml.train` first."
            )

        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.model = joblib.load(model_path)
        self.model_name: str = str(self.meta["chosen_model"])
        self.feature_columns: list[str] = list(self.meta.get("feature_columns", FEATURE_COLUMNS))

        self.xgb_model = joblib.load(xgb_path) if xgb_path.exists() else None
        self.explainer = shap.TreeExplainer(self.xgb_model) if self.xgb_model is not None else None

    def _top_shap_reasons(self, x_row: np.ndarray, features: dict[str, float], k: int = 3) -> list[dict[str, Any]]:
        if self.explainer is None:
            return []
        raw_vals = self.explainer.shap_values(x_row)
        arr = np.asarray(raw_vals)
        if arr.ndim == 3:
            # Binary classifiers sometimes return (n_samples, n_features, 2)
            sv = arr[0, :, 1]
        elif arr.ndim == 2:
            sv = arr[0]
        else:
            sv = arr

        ranked = sorted(
            (
                (col, float(features[col]), float(sv[idx]))
                for idx, col in enumerate(self.feature_columns)
            ),
            key=lambda item: abs(item[2]),
            reverse=True,
        )[:k]

        reasons: list[dict[str, Any]] = []
        for col, val, contrib in ranked:
            direction = "increases_win_prob" if contrib >= 0 else "decreases_win_prob"
            arrow = "+" if contrib >= 0 else ""
            reasons.append(
                {
                    "feature": col,
                    "label": FEATURE_LABELS.get(col, col),
                    "value": round(val, 2),
                    "shap_value": round(contrib, 4),
                    "direction": direction,
                    "summary": f"{FEATURE_LABELS.get(col, col)}={val:g} ({arrow}{contrib:.3f} log-odds)",
                }
            )
        return reasons

    def __call__(
        self,
        evidence: dict[str, Any],
        rule_results: list[RuleResult],
        as_of: datetime,
    ) -> dict[str, Any]:
        start = time.perf_counter()
        features = extract_case_features(evidence, rule_results, as_of=as_of)
        x_row = np.array([[features[col] for col in self.feature_columns]], dtype=np.float32)

        prob = float(self.model.predict_proba(x_row)[0, 1])
        top_reasons = self._top_shap_reasons(x_row, features, k=3)
        latency_ms = (time.perf_counter() - start) * 1000.0

        return {
            "probability": round(prob, 4),
            "label": "synthetic demo estimate",
            "model_name": self.model_name,
            "top_reasons": top_reasons,
            "latency_ms": round(latency_ms, 2),
        }


def load_default_scorer(artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR) -> DisputeScorer | None:
    """Return a DisputeScorer if trained artifacts exist, else None."""
    meta_path = Path(artifacts_dir) / "model_meta.json"
    model_path = Path(artifacts_dir) / "chosen_model.joblib"
    if meta_path.exists() and model_path.exists():
        return DisputeScorer(artifacts_dir=artifacts_dir)
    return None
