"""Phase 1 tests: schema, determinism, foreign keys, and pre-outcome features."""

from __future__ import annotations

from pathlib import Path

from core.db import get_connection
from data.generate import compute_db_digest, generate_database


def test_generator_is_deterministic(tmp_path: Path) -> None:
    db_a = tmp_path / "a.db"
    db_b = tmp_path / "b.db"

    counts_a = generate_database(db_a, seed=42, n_historical=3000)
    counts_b = generate_database(db_b, seed=42, n_historical=3000)

    assert counts_a == counts_b
    assert counts_a["historical_cases"] == 3000
    assert counts_a["policies"] == 2
    assert counts_a["disputes"] >= 20
    assert compute_db_digest(db_a) == compute_db_digest(db_b)


def test_different_seed_changes_historical_data(tmp_path: Path) -> None:
    db_a = tmp_path / "a.db"
    db_b = tmp_path / "b.db"

    generate_database(db_a, seed=42, n_historical=200)
    generate_database(db_b, seed=99, n_historical=200)

    assert compute_db_digest(db_a) != compute_db_digest(db_b)


def test_schema_columns_and_id_prefixes(tmp_path: Path) -> None:
    db = tmp_path / "schema.db"
    generate_database(db, seed=42, n_historical=100)

    conn = get_connection(db)
    try:
        expected_tables = {
            "transactions",
            "shipments",
            "policies",
            "disputes",
            "audit_log",
            "historical_cases",
        }
        actual_tables = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            if not r["name"].startswith("sqlite_")
        }
        assert expected_tables.issubset(actual_tables)

        assert all(r["id"].startswith("TXN-") for r in conn.execute("SELECT id FROM transactions").fetchall())
        assert all(r["id"].startswith("SHIP-") for r in conn.execute("SELECT id FROM shipments").fetchall())
        assert all(r["id"].startswith("POL-") for r in conn.execute("SELECT id FROM policies").fetchall())
        assert all(r["id"].startswith("DSP-") for r in conn.execute("SELECT id FROM disputes").fetchall())

        # Check foreign key integrity
        fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        assert fk_violations == []

        # Ensure historical_cases contains both outcomes and both dispute types
        outcomes = {r["outcome"] for r in conn.execute("SELECT DISTINCT outcome FROM historical_cases").fetchall()}
        types = {r["dispute_type"] for r in conn.execute("SELECT DISTINCT dispute_type FROM historical_cases").fetchall()}
        assert outcomes == {0, 1}
        assert types == {"fraud", "not_received"}

        # Ensure no outcome-leaking columns exist in historical_cases
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(historical_cases)").fetchall()}
        for forbidden in ("resolution", "win_prob", "predicted_outcome", "decision", "status"):
            assert forbidden not in cols
    finally:
        conn.close()
