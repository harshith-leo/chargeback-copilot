"""Phase 2 tests: deterministic rules engine (including CE 3.0 119/120/365/366 boundaries) and decision logic."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from core.decision import decide
from core.rules import (
    check_ce3_0,
    check_deadline,
    check_delivery_proof,
    check_descriptor_match,
    evaluate_all_rules,
)

REF = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_txn(
    tid: str,
    days_ago: int,
    cred: str = "hash-1",
    customer_id: str = "CUST-1",
    device_id: str = "DEV-1",
    ip: str = "198.51.100.1",
    address: str = "1 Main St",
    descriptor: str = "ACME SHOP ONLINE",
    amount: float = 100.0,
) -> dict:
    return {
        "id": tid,
        "customer_id": customer_id,
        "amount": amount,
        "currency": "USD",
        "created_at": _iso(REF - timedelta(days=days_ago)),
        "payment_credential_hash": cred,
        "device_id": device_id,
        "ip": ip,
        "shipping_address": address,
        "descriptor": descriptor,
        "avs_match": 1,
    }


def _make_dispute(
    did: str = "DSP-T1",
    txn_id: str = "TXN-MAIN",
    dtype: str = "fraud",
    respond_delta_days: int = 10,
) -> dict:
    return {
        "id": did,
        "transaction_id": txn_id,
        "type": dtype,
        "reason_code": "10.4" if dtype == "fraud" else "13.1",
        "opened_at": _iso(REF),
        "respond_by": _iso(REF + timedelta(days=respond_delta_days)),
        "customer_message": "Test dispute",
        "status": "open",
    }


def test_deadline_pass_and_fail() -> None:
    pass_res = check_deadline(_make_dispute(respond_delta_days=5), as_of=REF)
    assert pass_res.status == "pass"
    assert pass_res.source_ids == ["DSP-T1"]
    assert pass_res.required is True

    exact_res = check_deadline(_make_dispute(respond_delta_days=0), as_of=REF)
    assert exact_res.status == "pass"

    fail_res = check_deadline(_make_dispute(respond_delta_days=-1), as_of=REF)
    assert fail_res.status == "fail"
    assert fail_res.source_ids == ["DSP-T1"]


def test_descriptor_match_pass_and_fail() -> None:
    txn_ok = _make_txn("TXN-1", 10, descriptor="acme shop online")
    res_ok = check_descriptor_match(txn_ok, allowed_descriptors=["ACME SHOP ONLINE", "ACMESHOP*WEB"])
    assert res_ok.status == "pass"
    assert res_ok.source_ids == ["TXN-1"]

    txn_alt = _make_txn("TXN-2", 10, descriptor="ACMESHOP*WEB")
    assert check_descriptor_match(txn_alt, allowed_descriptors=["ACME SHOP ONLINE", "ACMESHOP*WEB"]).status == "pass"

    txn_bad = _make_txn("TXN-3", 10, descriptor="UNKNOWN STORE")
    res_bad = check_descriptor_match(txn_bad, allowed_descriptors=["ACME SHOP ONLINE"])
    assert res_bad.status == "fail"
    assert res_bad.source_ids == ["TXN-3"]


def test_delivery_proof_pass_fail_and_not_applicable() -> None:
    dispute_inr = _make_dispute(dtype="not_received")
    delivered_ship = {
        "id": "SHIP-1",
        "transaction_id": "TXN-MAIN",
        "status": "delivered",
        "delivered_at": _iso(REF - timedelta(days=3)),
        "signature": 1,
        "tracking_no": "1Z999AA",
    }
    res_pass = check_delivery_proof(dispute_inr, [delivered_ship])
    assert res_pass.status == "pass"
    assert res_pass.source_ids == ["SHIP-1"]
    assert res_pass.required is True

    # Missing shipment fails for not_received
    res_missing = check_delivery_proof(dispute_inr, [])
    assert res_missing.status == "fail"
    assert res_missing.source_ids == ["TXN-MAIN"]

    # In-transit fails for not_received
    in_transit = {**delivered_ship, "id": "SHIP-2", "status": "in_transit", "delivered_at": None}
    res_transit = check_delivery_proof(dispute_inr, [in_transit])
    assert res_transit.status == "fail"
    assert res_transit.source_ids == ["SHIP-2"]

    # Missing tracking_no fails for not_received
    no_tracking = {**delivered_ship, "id": "SHIP-3", "tracking_no": None}
    assert check_delivery_proof(dispute_inr, [no_tracking]).status == "fail"

    # For fraud, missing shipment is not_applicable and not required
    dispute_fraud = _make_dispute(dtype="fraud")
    res_na = check_delivery_proof(dispute_fraud, [])
    assert res_na.status == "not_applicable"
    assert res_na.required is False


@pytest.mark.parametrize(
    "days_pair,expected_status",
    [
        ((119, 119), "fail"),
        ((119, 200), "fail"),
        ((120, 200), "pass"),
        ((120, 365), "pass"),
        ((365, 366), "fail"),
        ((366, 366), "fail"),
    ],
)
def test_ce3_day_boundaries(days_pair: tuple[int, int], expected_status: str) -> None:
    dispute = _make_dispute(dtype="fraud")
    main_txn = _make_txn("TXN-MAIN", 10)
    prior = [
        _make_txn("TXN-P1", days_pair[0]),
        _make_txn("TXN-P2", days_pair[1]),
    ]
    res = check_ce3_0(dispute, main_txn, prior, disputed_transaction_ids={"TXN-MAIN"})
    assert res.status == expected_status
    assert "simplified" in res.reason.lower()
    assert res.required is False
    if expected_status == "pass":
        assert res.source_ids == ["TXN-P1", "TXN-P2"]


def test_ce3_matching_rules_and_exclusions() -> None:
    dispute = _make_dispute(dtype="fraud")
    main_txn = _make_txn("TXN-MAIN", 10, device_id="DEV-1", ip="10.0.0.1", customer_id="C1", address="Addr1")

    # Fails if only device_id matches (needs device/IP + at least one more)
    only_device = [
        _make_txn("TXN-A", 150, device_id="DEV-1", ip="9.9.9.9", customer_id="C-OTHER", address="Other"),
        _make_txn("TXN-B", 200, device_id="DEV-1", ip="8.8.8.8", customer_id="C-OTHER", address="Other"),
    ]
    assert check_ce3_0(dispute, main_txn, only_device, set()).status == "fail"

    # Fails if customer_id + address match, but NEITHER device_id NOR ip matches
    no_dev_or_ip = [
        _make_txn("TXN-A", 150, device_id="DEV-X", ip="9.9.9.9", customer_id="C1", address="Addr1"),
        _make_txn("TXN-B", 200, device_id="DEV-Y", ip="8.8.8.8", customer_id="C1", address="Addr1"),
    ]
    assert check_ce3_0(dispute, main_txn, no_dev_or_ip, set()).status == "fail"

    # Passes with IP + shipping_address (even if device_id and customer_id differ)
    ip_plus_addr = [
        _make_txn("TXN-A", 150, device_id="DEV-X", ip="10.0.0.1", customer_id="C-OTHER", address="Addr1"),
        _make_txn("TXN-B", 200, device_id="DEV-Y", ip="10.0.0.1", customer_id="C-OTHER", address="Addr1"),
    ]
    res_pass = check_ce3_0(dispute, main_txn, ip_plus_addr, set())
    assert res_pass.status == "pass"
    assert res_pass.source_ids == ["TXN-A", "TXN-B"]

    # Excludes disputed prior transaction
    assert check_ce3_0(dispute, main_txn, ip_plus_addr, {"TXN-A"}).status == "fail"

    # Excludes different payment credential hash
    diff_cred = [
        _make_txn("TXN-A", 150, cred="hash-other"),
        _make_txn("TXN-B", 200, cred="hash-1"),
    ]
    assert check_ce3_0(dispute, main_txn, diff_cred, set()).status == "fail"

    # Not applicable for not_received
    res_na = check_ce3_0(_make_dispute(dtype="not_received"), main_txn, ip_plus_addr, set())
    assert res_na.status == "not_applicable"


def test_decision_priority_order() -> None:
    d = _make_dispute(dtype="fraud", respond_delta_days=5)
    t = _make_txn("TXN-MAIN", 10, amount=100.0)
    rules_pass = evaluate_all_rules(d, t, [], [], set(), as_of=REF, allowed_descriptors=["ACME SHOP ONLINE"])

    # Without probability (pre-Phase 5)
    assert decide(100.0, rules_pass).action == "CONTEST"
    # High amount overrides everything -> ESCALATE
    assert decide(500.01, rules_pass).action == "ESCALATE"
    # Missing evidence -> ESCALATE
    assert decide(100.0, rules_pass, missing_evidence=["shipment"]).action == "ESCALATE"
    # Prompt injection -> ESCALATE
    assert decide(100.0, rules_pass, injection_suspected=True).action == "ESCALATE"
    # Verification failure -> ESCALATE
    assert decide(100.0, rules_pass, verification_passed=False).action == "ESCALATE"

    # Expired deadline -> ACCEPT (unless escalated)
    d_late = _make_dispute(dtype="fraud", respond_delta_days=-2)
    rules_late = evaluate_all_rules(d_late, t, [], [], set(), as_of=REF, allowed_descriptors=["ACME SHOP ONLINE"])
    assert decide(100.0, rules_late).action == "ACCEPT"
    # High amount takes priority over expired deadline
    assert decide(700.0, rules_late).action == "ESCALATE"

    # With probability (Phase 5 bands)
    assert decide(100.0, rules_pass, win_probability=0.39).action == "ACCEPT"
    assert decide(100.0, rules_pass, win_probability=0.40).action == "ESCALATE"
    assert decide(100.0, rules_pass, win_probability=0.50).action == "ESCALATE"
    assert decide(100.0, rules_pass, win_probability=0.60).action == "ESCALATE"
    assert decide(100.0, rules_pass, win_probability=0.61).action == "CONTEST"
