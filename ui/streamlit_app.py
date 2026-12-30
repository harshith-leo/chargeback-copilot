"""Streamlit reviewer dashboard for chargeback-copilot."""

from __future__ import annotations

import os
from typing import Any

import httpx
import pandas as pd
import streamlit as st

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
DEFAULT_AS_OF = os.getenv("DEMO_AS_OF", "2026-12-01T12:00:00Z")

st.set_page_config(
    page_title="chargeback-copilot",
    page_icon="🛡️",
    layout="wide",
)

st.title("chargeback-copilot — Payment Dispute Review")
st.caption(
    "Synthetic demo environment for Visa 10.4 (`fraud`) and 13.1 (`not_received`) disputes. "
    "This tool never submits anything to a bank."
)


def _api_get(base_url: str, path: str) -> tuple[bool, Any]:
    try:
        resp = httpx.get(f"{base_url}{path}", timeout=20.0)
        if resp.status_code >= 400:
            return False, resp.json().get("detail", resp.text)
        return True, resp.json()
    except Exception as exc:
        return False, str(exc)


def _api_post(base_url: str, path: str, payload: dict[str, Any]) -> tuple[int, Any]:
    try:
        resp = httpx.post(f"{base_url}{path}", json=payload, timeout=30.0)
        return resp.status_code, resp.json()
    except Exception as exc:
        return 0, {"detail": str(exc)}


with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API Base URL", value=DEFAULT_API_URL).rstrip("/")
    as_of = st.text_input("Reference Date (optional ISO)", value=DEFAULT_AS_OF)

    st.divider()
    st.subheader("Audit Log Integrity")
    if st.button("Verify Hash Chain", use_container_width=True):
        ok, data = _api_get(api_url, "/audit/verify")
        if ok and data.get("valid"):
            st.success(f"Valid ({data['total_rows']} entries)")
        elif ok:
            st.error(f"TAMPERED at row id={data.get('broken_at_id')}: {data.get('reason')}")
        else:
            st.error(f"Error: {data}")

ok, disputes = _api_get(api_url, "/disputes")
if not ok:
    st.error(f"Could not load disputes from `{api_url}/disputes`: {disputes}")
    st.info("Start the FastAPI backend with: `uvicorn app.main:app --reload`")
    st.stop()

if not disputes:
    st.warning("No disputes found in the database. Run `python -m data.generate` first.")
    st.stop()

df = pd.DataFrame(disputes)
with st.sidebar:
    st.divider()
    type_filter = st.multiselect("Dispute Type", sorted(df["type"].unique()), default=sorted(df["type"].unique()))
    status_filter = st.multiselect("Status", sorted(df["status"].unique()), default=sorted(df["status"].unique()))

filtered = df[df["type"].isin(type_filter) & df["status"].isin(status_filter)]

st.subheader("Case List")
st.dataframe(
    filtered[["id", "type", "reason_code", "amount", "currency", "descriptor", "respond_by", "status"]],
    use_container_width=True,
    hide_index=True,
)

case_ids = filtered["id"].tolist()
if not case_ids:
    st.info("No disputes match the active filters.")
    st.stop()

selected_id = st.selectbox("Select dispute to review", case_ids, index=0)

ok, detail = _api_get(api_url, f"/disputes/{selected_id}")
if not ok:
    st.error(f"Failed to load case detail: {detail}")
    st.stop()

txn = detail["transaction"]
disp = detail["dispute"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Amount", f"${float(txn['amount']):,.2f}")
c2.metric("Type", disp["type"])
c3.metric("Reason Code", disp["reason_code"])
c4.metric("Respond By", disp["respond_by"][:10])
c5.metric("Status", disp["status"])

if detail.get("injection_flags"):
    st.warning(
        f"Prompt injection pattern(s) detected in customer message: {', '.join(detail['injection_flags'])}. "
        "Case will be escalated."
    )

st.markdown("**Masked Customer Message (untrusted data)**")
st.info(detail.get("masked_customer_message") or "(empty)")

tab_txn, tab_ship, tab_pol = st.tabs(["Transaction", "Shipments", "Policy"])
with tab_txn:
    st.json(txn)
with tab_ship:
    if detail["shipments"]:
        st.dataframe(pd.DataFrame(detail["shipments"]), use_container_width=True, hide_index=True)
    else:
        st.warning("No shipment records found for this transaction.")
with tab_pol:
    if detail.get("policy"):
        st.markdown(detail["policy"]["text"])
    else:
        st.warning("No matching policy found.")

st.divider()
if st.button("Analyze Case", type="primary"):
    payload = {"as_of": as_of} if as_of.strip() else {}
    code, result = _api_post(api_url, f"/disputes/{selected_id}/analyze", payload)
    if code == 200:
        st.session_state[f"analysis_{selected_id}"] = result
        st.success(f"Analysis complete. Audit head: `{result.get('audit_head_hash', '')[:12]}...`")
    else:
        st.error(f"Analyze failed (HTTP {code}): {result}")

analysis = st.session_state.get(f"analysis_{selected_id}")
if analysis:
    st.subheader("Rules Evaluation")
    st.dataframe(pd.DataFrame(analysis["rules"]), use_container_width=True, hide_index=True)

    if analysis.get("ml_score"):
        ml = analysis["ml_score"]
        st.subheader(f"Win Probability ({ml.get('label', 'synthetic demo estimate')})")
        m1, m2 = st.columns([1, 2])
        m1.metric("Estimated Win Probability", f"{ml['probability']:.1%}")
        m1.caption(f"Model: `{ml['model_name']}` ({ml.get('latency_ms', 0):.1f} ms)")
        if ml.get("top_reasons"):
            with m2:
                st.markdown("**Top SHAP Reasons**")
                st.dataframe(pd.DataFrame(ml["top_reasons"]), use_container_width=True, hide_index=True)

    dec = analysis["decision"]
    action_color = {"CONTEST": "success", "ACCEPT": "warning", "ESCALATE": "error"}.get(dec["action"], "info")
    getattr(st, action_color)(f"**Recommendation: {dec['action']}**\n\n" + "\n".join(f"- {r}" for r in dec["reasons"]))

    ver = analysis["verification"]
    draft = analysis["draft"]
    st.subheader("Draft Response & Citation Verification")
    if ver["passed"]:
        st.success(
            f"Verification PASSED — checked {len(ver['checked_ids'])} IDs, "
            f"{len(ver['checked_amounts'])} amounts, {len(ver['checked_dates'])} dates."
        )
    else:
        st.error("Verification BLOCKED:\n" + "\n".join(f"- {e}" for e in ver["errors"]))

    st.text_area("Draft Letter", value=draft["letter"], height=220, disabled=True)

    st.divider()
    st.subheader("Human Review Decision")
    reviewer = st.text_input("Reviewer name", value="reviewer-1", key=f"rev_{selected_id}")
    review_action = st.radio("Action", ["approve", "edit", "reject"], horizontal=True, key=f"act_{selected_id}")
    edited_text = None
    if review_action == "edit":
        edited_text = st.text_area(
            "Edited Draft Letter (re-verified on submit)",
            value=draft["letter"],
            height=220,
            key=f"edit_{selected_id}",
        )
    notes = st.text_input("Review notes", value="", key=f"notes_{selected_id}")

    if st.button("Submit Review", type="primary"):
        req: dict[str, Any] = {
            "action": review_action,
            "reviewer": reviewer,
            "notes": notes,
            "as_of": as_of if as_of.strip() else None,
        }
        if review_action == "edit":
            req["edited_letter"] = edited_text
        code, rdata = _api_post(api_url, f"/disputes/{selected_id}/review", req)
        if code == 200:
            st.success(f"Review saved: status is now `{rdata['status']}` (audit head `{rdata['audit_head_hash'][:12]}...`).")
        else:
            st.error(f"Review blocked/failed (HTTP {code}): {rdata.get('detail', rdata)}")
            if rdata.get("verification", {}).get("errors"):
                st.write(rdata["verification"]["errors"])

with st.expander("Audit Log for this Dispute"):
    ok_d, fresh_detail = _api_get(api_url, f"/disputes/{selected_id}")
    events = fresh_detail.get("audit_events", []) if ok_d else []
    if events:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "id": e["id"],
                        "timestamp": e["timestamp"],
                        "event": e["event"],
                        "prev_hash": e["prev_hash"][:12] + "...",
                        "hash": e["hash"][:12] + "...",
                    }
                    for e in events
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No audit events recorded yet for this dispute.")
