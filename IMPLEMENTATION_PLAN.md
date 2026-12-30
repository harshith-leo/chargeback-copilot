# chargeback-copilot: Implementation Plan

## Goal
A reviewer tool for card payment disputes. It gathers evidence, checks rules, estimates win probability, drafts a cited response and waits for human approval. All data is synthetic. It never submits anything to a bank.

Scope of v1: `fraud` (Visa 10.4, card-absent) and `not_received`.

## Ground rules
- Python 3.11+, FastAPI, Pydantic v2, pandas, SQLite, scikit-learn, XGBoost, TabPFN (optional), SHAP, Streamlit, pytest, Docker Compose.
- Rules, decisions and verification are plain code. The LLM only writes text.
- Secrets come from environment variables. Commit `.env.example`, never `.env`.
- Tests run offline using a fake LLM client.
- LLM providers: Gemini or Ollama behind one interface; model name set by env var.
- No vector database in v1. Policies are looked up by dispute type.
- Use current library documentation; do not guess APIs.

## Layout
```
app/        FastAPI routes and schemas
core/       rules.py, decision.py, evidence.py, verify.py, masking.py, audit.py
data/       generate.py, policies/
ml/         train.py, predict.py
llm/        client.py, prompts.py
ui/         streamlit_app.py
eval/       cases.jsonl, run_eval.py
tests/
```

## Data model
- `transactions`: id (TXN-), customer_id, amount, currency, created_at, payment_credential_hash, device_id, ip, shipping_address, descriptor, avs_match
- `shipments`: id (SHIP-), transaction_id, status, delivered_at, signature, tracking_no
- `policies`: id (POL-), dispute_type, title, text
- `disputes`: id (DSP-), transaction_id, type, reason_code, opened_at, respond_by, customer_message, status
- `audit_log`: id, dispute_id, timestamp, event, payload_json, prev_hash, hash

`respond_by` is stored per dispute. Do not hardcode network time limits.

## Decision logic
Evaluate in this order. Thresholds live in one config file.
1. ESCALATE if the amount is above the limit, key evidence is missing, prompt injection is suspected, citation verification fails, or probability is 0.40 to 0.60.
2. ACCEPT if the deadline has passed or probability is below 0.40.
3. CONTEST if required rules pass and probability is above 0.60.
4. Otherwise ESCALATE.

Before Phase 5 there is no probability, so skip the probability conditions.

Required rules: deadline and descriptor for both types; delivery proof for `not_received`. CE 3.0 is a bonus signal for `fraud`, not required.

## Phases
Each phase ends with passing tests, a short README update and a git commit.

### Phase 1: Setup and data
- Scaffold the layout, dependencies, `.env.example` and `.gitignore`.
- Create the tables and a seeded generator: about 3,000 labelled historical cases with random noise, plus linked demo records.
- Model features must be known before the outcome.

Done when: one command recreates identical data.

### Phase 2: Rules engine
- Checks: deadline, descriptor match, delivery proof, CE 3.0.
- CE 3.0 (10.4 only): at least two earlier undisputed transactions on the same payment credential, 120 to 365 days before the dispute, matching the disputed one on device ID or IP plus at least one more of user ID, IP, shipping address, device ID. Use the merchant's own history only. Mark this as a simplified version of Visa's rule.
- Each result has: rule, pass/fail/not_applicable, reason, source IDs.

Done when: tests cover 119, 120, 365 and 366 days, and each rule's pass and fail paths.

### Phase 3: Evidence and drafting
- Evidence retrieval and endpoints: `GET /disputes`, `GET /disputes/{id}`, `POST /disputes/{id}/analyze`.
- Mask emails, addresses, card numbers and names. Send the LLM only required fields.
- Treat customer messages as untrusted data and flag injection attempts.
- LLM returns JSON: letter, claims (text, source_id, values), missing_evidence.
- Verify every cited ID belongs to this case and every amount and date matches, including those in the letter text. Block the draft otherwise.

Done when: a wrong ID, amount or date is blocked in tests.

### Phase 4: Review dashboard
- Case list and case view: evidence, rules, recommendation, draft.
- `POST /disputes/{id}/review` with approve, edit or reject. Re-verify edited drafts.
- Hash-chained audit log for every step, with a verify command.

Done when: a case can be completed end to end and a changed log row is detected.

### Phase 5: ML score
- Compare logistic regression, XGBoost and TabPFN (skip TabPFN if `TABPFN_TOKEN` is unset).
- Separate train, validation and test splits. Choose on validation, report test once.
- Report PR-AUC, Brier score and latency. Calibrate if needed.
- Show the top three SHAP reasons for the tree model. Label scores "synthetic demo estimate".

Done when: the comparison table is saved and the chosen model drives the decision logic.

### Phase 6: Evaluation
- About 50 hand-written cases with expected outcomes, including injection attempts.
- Compare the full system with an LLM-only baseline: wrong citations, missed rules, wrong actions, latency, cost.
- Report failures as well as successes. Never edit expected results to make tests pass.

Done when: one command produces the results table.

### Phase 7: Packaging
- Docker Compose, README with architecture diagram, setup, results and limitations.
- Instructions for deploying the Streamlit demo.

Done when: a fresh clone runs with one command after setting `.env`.
