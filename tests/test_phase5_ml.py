"""Phase 5 tests: model comparison, TabPFN skip, SHAP top-3 reasons, and ML-driven decision logic."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from core.config import REFERENCE_DATE
from core.rules import parse_iso
from data.generate import generate_database
from llm.client import FakeLLMClient
from ml.predict import DisputeScorer
from ml.train import train_and_evaluate


def test_train_and_compare_saves_table_and_skips_tabpfn(tmp_path: Path) -> None:
    db = tmp_path / "ml.db"
    generate_database(db, seed=42, n_historical=600)

    art_dir = tmp_path / "artifacts"
    comp_json = tmp_path / "comparison.json"
    comp_md = tmp_path / "comparison.md"

    report = train_and_evaluate(
        db_path=db,
        artifacts_dir=art_dir,
        comparison_json_path=comp_json,
        comparison_md_path=comp_md,
        tabpfn_token="",
    )

    assert report["splits"] == {"train": 360, "val": 120, "test": 120}
    assert report["chosen_model"] in {"logistic_regression", "xgboost"}
    assert report["label"] == "synthetic demo estimate"
    assert 0.0 <= report["test_metrics"]["pr_auc"] <= 1.0
    assert 0.0 <= report["test_metrics"]["brier"] <= 1.0

    by_model = {r["model"]: r for r in report["comparison"]}
    assert by_model["logistic_regression"]["status"] == "evaluated"
    assert by_model["xgboost"]["status"] == "evaluated"
    assert "skipped" in by_model["tabpfn"]["status"]

    assert (art_dir / "chosen_model.joblib").exists()
    assert (art_dir / "xgb_shap_model.joblib").exists()
    assert comp_json.exists()
    assert comp_md.exists()
    loaded = json.loads(comp_json.read_text(encoding="utf-8"))
    assert loaded["chosen_model"] == report["chosen_model"]
    assert "PR-AUC" in comp_md.read_text(encoding="utf-8")


def test_scorer_returns_label_and_top_three_shap_reasons(tmp_path: Path) -> None:
    db = tmp_path / "ml.db"
    generate_database(db, seed=42, n_historical=600)
    art_dir = tmp_path / "artifacts"
    train_and_evaluate(
        db_path=db,
        artifacts_dir=art_dir,
        comparison_json_path=tmp_path / "c.json",
        comparison_md_path=tmp_path / "c.md",
        tabpfn_token="",
    )

    scorer = DisputeScorer(artifacts_dir=art_dir)
    app = create_app(db_path=str(db), llm_client=FakeLLMClient(), ml_scorer=scorer)
    client = TestClient(app)

    resp = client.post("/disputes/DSP-0001/analyze", json={"as_of": REFERENCE_DATE})
    assert resp.status_code == 200
    data = resp.json()

    ml = data["ml_score"]
    assert ml is not None
    assert 0.0 <= ml["probability"] <= 1.0
    assert ml["label"] == "synthetic demo estimate"
    assert len(ml["top_reasons"]) == 3
    for reason in ml["top_reasons"]:
        assert reason["feature"]
        assert reason["direction"] in {"increases_win_prob", "decreases_win_prob"}
    assert data["decision"]["win_probability"] == ml["probability"]


def test_ml_score_drives_decision_bands(tmp_path: Path) -> None:
    db = tmp_path / "ml.db"
    generate_database(db, seed=42, n_historical=100)

    def _fixed_scorer(prob: float):
        def _score(evidence, rule_results, as_of):
            return {
                "probability": prob,
                "label": "synthetic demo estimate",
                "model_name": "stub",
                "top_reasons": [],
                "latency_ms": 0.1,
            }
        return _score

    for prob, expected in [(0.25, "ACCEPT"), (0.50, "ESCALATE"), (0.85, "CONTEST")]:
        app = create_app(db_path=str(db), llm_client=FakeLLMClient(), ml_scorer=_fixed_scorer(prob))
        resp = TestClient(app).post("/disputes/DSP-0001/analyze", json={"as_of": REFERENCE_DATE})
        assert resp.status_code == 200
        assert resp.json()["decision"]["action"] == expected
        assert resp.json()["decision"]["win_probability"] == prob


def test_tabiclv2_skipped_offline_and_skip_test_flag(tmp_path: Path) -> None:
    db = tmp_path / "ml.db"
    generate_database(db, seed=42, n_historical=200)
    comp_md = tmp_path / "comparison.md"

    report = train_and_evaluate(
        db_path=db,
        artifacts_dir=tmp_path / "artifacts",
        comparison_json_path=tmp_path / "comparison.json",
        comparison_md_path=comp_md,
        tabpfn_token="",
        run_tabicl=False,
        allow_tabicl_download=False,
        evaluate_test=False,
    )

    by_model = {r["model"]: r for r in report["comparison"]}
    assert "skipped" in by_model["tabiclv2"]["status"]
    assert report["test_metrics"] is None
    assert "Not evaluated" in comp_md.read_text(encoding="utf-8")
