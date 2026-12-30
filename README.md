# chargeback-copilot

A payment dispute review assistant for `fraud` (Visa 10.4, card-absent) and `not_received` (13.1) disputes. It gathers evidence, evaluates deterministic rules, drafts a cited response, and waits for human approval. All data is synthetic. It never submits anything to a bank.

## Setup

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
cp .env.example .env
```

## Phase Status

- **Phase 1 (Setup and data)**: Complete. Scaffolded project layout, SQLite schema (`transactions`, `shipments`, `policies`, `disputes`, `audit_log`, `historical_cases`), policy files under `data/policies/`, and deterministic data generator (`data/generate.py`).
- **Phase 2 (Rules engine)**: Complete. Implemented deterministic rule checks (`core/rules.py`: deadline, descriptor match, delivery proof, simplified Visa CE 3.0) and priority decision logic (`core/decision.py`).
- **Phase 3 (Evidence and drafting)**: Complete. Implemented evidence retrieval (`core/evidence.py`), PII masking and prompt-injection detection (`core/masking.py`), unified LLM client (`llm/client.py`: fake/Gemini/Ollama), strict ID/amount/date verifier (`core/verify.py`), and FastAPI endpoints (`GET /disputes`, `GET /disputes/{id}`, `POST /disputes/{id}/analyze`).
- **Phase 4 (Review dashboard)**: Complete. Added hash-chained audit log with CLI verifier (`core/audit.py`), `POST /disputes/{id}/review` (approve/edit/reject with edit re-verification), `GET /audit/verify`, and Streamlit dashboard (`ui/streamlit_app.py`).
- **Phase 5 (ML score)**: Complete. Added shared feature pipeline (`ml/features.py`), chronological train/val/test training & comparison (`ml/train.py`), calibration check, saved comparison table (`ml/comparison_table.md`, `ml/comparison_table.json`), and inference with top 3 tree-SHAP reasons labeled `synthetic demo estimate` (`ml/predict.py`).

## ML Model Comparison (Phase 5)

Train and evaluate:

```bash
.venv/Scripts/python.exe -m ml.train --db-path data/chargeback.db
```

Selected on validation split (`train=1800 / val=600 / test=600` chronological): **`tabpfn`** (test PR-AUC `0.8882`, Brier `0.1515`, single-row latency `74.304 ms`). See `ml/comparison_table.md` for full comparison against `logistic_regression` and `xgboost`. Top 3 SHAP reasons are computed from the saved XGBoost tree model (`xgb_shap_model.joblib`). TabPFN is skipped cleanly when `TABPFN_TOKEN` is unset.

## Commands

Generate deterministic synthetic data (3,000 historical cases + linked demo disputes):

```bash
.venv/Scripts/python.exe -m data.generate
```

Run tests:

```bash
.venv/Scripts/pytest.exe
```

## Configuration

See `.env.example` for environment variables. `LLM_PROVIDER` defaults to `fake` so tests and demos run offline without API keys.
