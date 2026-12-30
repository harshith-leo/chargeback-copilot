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

## ML Model Comparison (Phase 5 + TabICLv2)

Train and evaluate (offline-safe defaults; TabPFN and TabICLv2 are skipped unless explicitly configured/enabled):

```bash
.venv/Scripts/python.exe -m ml.train --db-path data/chargeback.db
```

To include TabICLv2 (`tabicl==2.2.1`) from a local checkpoint without touching the test set, set `TABICL_MODEL_PATH` in `.env` (never commit `*.ckpt` files) and run:

```bash
.venv/Scripts/python.exe -m ml.train --db-path data/chargeback.db --run-tabicl --skip-test
```

Validation split comparison (`train=1800 / val=600 / test=600` chronological, 14 features; speed/latency is intentionally omitted because models were run on different laptops):

| Model | Source | Val PR-AUC | Val Brier |
| --- | --- | ---: | ---: |
| `logistic_regression` | Earlier Phase 5 saved results | `0.8871` | `0.1628` |
| `xgboost` | Earlier Phase 5 saved results | `0.8975` | `0.1541` |
| `tabpfn` | Earlier Phase 5 saved results | `0.9152` | `0.1455` |
| `tabiclv2` | Added afterward (`tabicl==2.2.1`, local `.ckpt`) | **`0.9160`** | `0.1473` |

Selected model (by validation PR-AUC, Brier tie-break): **`tabiclv2`**.

> **Post-hoc evaluation note**: TabICLv2 was added **after** the earlier Phase 5 test evaluation of `tabpfn`. Its one-time test set evaluation (`n=600`) achieved PR-AUC **`0.8963`**, Brier **`0.1529`**. For reference, the earlier Phase 5 test evaluation of `tabpfn` reported PR-AUC `0.8882`, Brier `0.1515`.

See `ml/comparison_table.md` and `ml/comparison_table.json` for full details. Decision logic (`0.40 / 0.60` probability bands in `core/config.py`) uses `tabiclv2` win probabilities (`chosen_model.joblib`), and top 3 SHAP reasons continue to be computed from the saved XGBoost tree model (`xgb_shap_model.joblib`). Scores are labeled `synthetic demo estimate`. Both `tabpfn` (skipped when `TABPFN_TOKEN` is unset) and `tabiclv2` (disabled by default in `ml.train` with `allow_auto_download=False`) keep tests offline.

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
