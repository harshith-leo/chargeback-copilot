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
