# Design Decisions

This file records choices made where `IMPLEMENTATION_PLAN.md` leaves details open.

1. **Python version (3.13 in `.venv`)**: The plan specifies Python 3.11+. Using Python 3.13 via `uv` for reliable prebuilt Windows wheels across `xgboost`, `shap`, `scikit-learn`, and `pandas`.
2. **Deterministic reference date for data generation**: `data/generate.py` uses a fixed `REFERENCE_DATE = "2026-12-01T12:00:00Z"` and fixed seed (`42` by default) so running the generator twice yields identical database contents (including IDs, timestamps, and synthetic historical cases).
3. **Separate `historical_cases` table in SQLite**: In addition to the five core tables specified in the plan (`transactions`, `shipments`, `policies`, `disputes`, `audit_log`), the database includes a `historical_cases` table holding ~3,000 labelled synthetic disputes with strictly pre-outcome features for Phase 5 ML training. The core tables contain linked demo records for rules, drafting, review, and dashboard workflows.
4. **Merchant descriptor configuration**: Valid billing descriptors live in `core/config.py` (configurable via `MERCHANT_DESCRIPTORS` env var, defaulting to `ACME SHOP ONLINE,ACMESHOP*WEB`). Descriptor matching normalizes case and strips excess whitespace/punctuation.
5. **Decision thresholds in `core/config.py`**: All thresholds (`HIGH_AMOUNT_LIMIT = 500.0`, `PROB_LOW = 0.40`, `PROB_HIGH = 0.60`, `CE3_MIN_DAYS = 120`, `CE3_MAX_DAYS = 365`, `CE3_MIN_QUALIFYING_TXNS = 2`) live in `core/config.py` alongside `Settings`.
6. **Offline-safe default LLM provider**: `LLM_PROVIDER` defaults to `fake` so the app, tests, and evaluation run offline without requiring API keys.
7. **Policies stored on disk and seeded into SQLite**: Policy summaries for `fraud` (Visa 10.4) and `not_received` live under `data/policies/` and are loaded into the `policies` table by `data/generate.py`. No vector database is used.
8. **Local TabPFN configuration (`tabpfn==10.5.0`)**: Uses `device="cpu"`, `n_estimators=4`, and `fit_mode="fit_with_cache"` so local KV-cached single-row inference runs in ~80 ms on CPU while preserving high validation PR-AUC. Top 3 SHAP explanations continue to come from the saved XGBoost tree model (`xgb_shap_model.joblib`), as specified in the plan ("top three SHAP reasons for the tree model").
