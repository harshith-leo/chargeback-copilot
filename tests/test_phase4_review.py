"""Phase 4 tests: end-to-end review workflow, edit re-verification, and audit hash-chain tamper detection."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from core.audit import verify_audit_log
from core.config import REFERENCE_DATE
from core.db import get_connection
from data.generate import generate_database
from llm.client import FakeLLMClient


def _setup_db(tmp_path: Path) -> Path:
    db = tmp_path / "review.db"
    generate_database(db, seed=42, n_historical=100)
    return db


def test_end_to_end_analyze_and_approve(tmp_path: Path) -> None:
    db = _setup_db(tmp_path)
    client = TestClient(create_app(db_path=str(db), llm_client=FakeLLMClient()))

    r_analyze = client.post("/disputes/DSP-0001/analyze", json={"as_of": REFERENCE_DATE})
    assert r_analyze.status_code == 200
    assert r_analyze.json()["audit_head_hash"]

    r_approve = client.post(
        "/disputes/DSP-0001/review",
        json={"action": "approve", "reviewer": "alice", "notes": "Evidence verified."},
    )
    assert r_approve.status_code == 200
    assert r_approve.json()["status"] == "approved"

    r_detail = client.get("/disputes/DSP-0001")
    assert r_detail.status_code == 200
    assert r_detail.json()["dispute"]["status"] == "approved"
    events = [e["event"] for e in r_detail.json()["audit_events"]]
    assert "evidence_gathered" in events
    assert "rules_evaluated" in events
    assert "draft_generated" in events
    assert "draft_verified" in events
    assert "decision_made" in events
    assert "review_approved" in events

    r_verify = client.get("/audit/verify")
    assert r_verify.status_code == 200
    assert r_verify.json()["valid"] is True
    assert r_verify.json()["total_rows"] >= 6


def test_edit_reverification_passes_and_blocks(tmp_path: Path) -> None:
    db = _setup_db(tmp_path)
    client = TestClient(create_app(db_path=str(db), llm_client=FakeLLMClient()))

    r_analyze = client.post("/disputes/DSP-0001/analyze", json={"as_of": REFERENCE_DATE})
    good_letter = r_analyze.json()["draft"]["letter"] + "\n\nReviewed and ready."

    # Bad edit introducing a fabricated amount and wrong ID must be blocked
    bad_edit = client.post(
        "/disputes/DSP-0001/review",
        json={
            "action": "edit",
            "reviewer": "bob",
            "edited_letter": "Per TXN-99999, the amount was $777.00.",
            "as_of": REFERENCE_DATE,
        },
    )
    assert bad_edit.status_code == 422
    assert bad_edit.json()["verification"]["blocked"] is True
    assert client.get("/disputes/DSP-0001").json()["dispute"]["status"] == "analyzed"

    # Good edit passes re-verification and updates status to approved
    ok_edit = client.post(
        "/disputes/DSP-0001/review",
        json={
            "action": "edit",
            "reviewer": "bob",
            "edited_letter": good_letter,
            "as_of": REFERENCE_DATE,
        },
    )
    assert ok_edit.status_code == 200
    assert ok_edit.json()["status"] == "approved"
    assert ok_edit.json()["verification"]["passed"] is True

    # Audit chain remains intact even with blocked edit recorded
    assert verify_audit_log(db)["valid"] is True


def test_reject_workflow(tmp_path: Path) -> None:
    db = _setup_db(tmp_path)
    client = TestClient(create_app(db_path=str(db), llm_client=FakeLLMClient()))
    client.post("/disputes/DSP-0010/analyze", json={"as_of": REFERENCE_DATE})

    r_rej = client.post(
        "/disputes/DSP-0010/review",
        json={"action": "reject", "reviewer": "carol", "notes": "Weak carrier scan."},
    )
    assert r_rej.status_code == 200
    assert r_rej.json()["status"] == "rejected"
    assert client.get("/disputes/DSP-0010").json()["dispute"]["status"] == "rejected"


def test_audit_log_tamper_detection_and_cli(tmp_path: Path) -> None:
    db = _setup_db(tmp_path)
    client = TestClient(create_app(db_path=str(db), llm_client=FakeLLMClient()))
    client.post("/disputes/DSP-0001/analyze", json={"as_of": REFERENCE_DATE})
    client.post("/disputes/DSP-0001/review", json={"action": "approve", "reviewer": "alice"})

    # CLI passes before tampering
    ok_proc = subprocess.run(
        [sys.executable, "-m", "core.audit", "verify", "--db-path", str(db)],
        capture_output=True,
        text=True,
    )
    assert ok_proc.returncode == 0

    # Tamper with row 2 payload_json directly in SQLite
    conn = get_connection(db)
    try:
        conn.execute("UPDATE audit_log SET payload_json = '{\"tampered\": true}' WHERE id = 2")
        conn.commit()
    finally:
        conn.close()

    report = verify_audit_log(db)
    assert report["valid"] is False
    assert report["broken_at_id"] == 2

    # CLI fails after tampering
    bad_proc = subprocess.run(
        [sys.executable, "-m", "core.audit", "verify", "--db-path", str(db)],
        capture_output=True,
        text=True,
    )
    assert bad_proc.returncode == 1
