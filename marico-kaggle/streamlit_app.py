"""Streamlit operations console for the local Marico retailer order-taking prototype."""
from __future__ import annotations

import json
import os
import pathlib
import sys
from datetime import datetime

import pandas as pd
import streamlit as st


PROJECT = pathlib.Path(__file__).resolve().parent
OUTPUT_CORE = PROJECT / "source" / "dryrun_out" / "08_deliverables_oms_impact_scale" / "working" / "release" / "marico-core"
LOCAL_CORE = PROJECT / "local_run" / "input" / "marico-core"
DEFAULT_CORE = OUTPUT_CORE if (OUTPUT_CORE / "data" / "processed" / "marico.db").exists() else LOCAL_CORE
ARTIFACTS = PROJECT / "local_run" / "streamlit" / "artifacts" / "calls"
LATENCY = PROJECT / "local_run" / "streamlit" / "reports" / "turn_latency.csv"

st.set_page_config(
    page_title="Marico Order Desk",
    page_icon="🥥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1500px;}
      [data-testid="stMetric"] {background: #f7f9fc; border: 1px solid #e6eaf0; padding: 12px 16px; border-radius: 12px;}
      [data-testid="stChatMessage"] {border: 1px solid #edf0f5; border-radius: 12px; padding: 12px 14px;}
      .eyebrow {color:#637083; font-size:.78rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase;}
      .muted {color:#697586; font-size:.9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading local agent and synthetic retailer data…")
def load_agent(core_path: str):
    core = pathlib.Path(core_path).expanduser().resolve()
    if not (core / "marico_core").is_dir() or not (core / "data" / "processed" / "marico.db").exists():
        raise FileNotFoundError(
            f"Built Marico core not found at {core}. Run the local notebooks through NB08 first, "
            "or set MARICO_CORE_DIR to a release/marico-core directory containing data/processed/marico.db."
        )
    if str(core) not in sys.path:
        sys.path.insert(0, str(core))
    from marico_core.orchestration.runtime import build_stack
    from marico_core.orchestration.session import CallSession

    # This is the local text prototype: deterministic NLU/templates and no GPU model loading.
    stack = build_stack(use_llm=False, use_speech=False)
    return stack, CallSession, core


def session_rows(session):
    rows = []
    for turn in session.turns:
        rows.append(
            {
                "time": turn.get("ts"),
                "speaker": "Agent" if turn.get("speaker") == "agent" else "Retailer",
                "language": turn.get("lang", ""),
                "phase": turn.get("phase", ""),
                "message": turn.get("text", ""),
                "raw_transcript": turn.get("raw_asr", ""),
            }
        )
    return rows


def recent_calls():
    if not ARTIFACTS.exists():
        return []
    rows = []
    for folder in sorted(ARTIFACTS.glob("CALL-*"), key=lambda p: p.stat().st_mtime, reverse=True)[:25]:
        summary = folder / "summary.md"
        if summary.exists():
            rows.append({"call_id": folder.name, "saved_at": datetime.fromtimestamp(folder.stat().st_mtime).isoformat(timespec="minutes"),
                         "summary": summary.read_text(encoding="utf-8")})
    return rows


core_dir = os.environ.get("MARICO_CORE_DIR", str(DEFAULT_CORE))
try:
    stack, CallSession, core_path = load_agent(core_dir)
except Exception as exc:
    st.title("🥥 Marico Order Desk")
    st.error(str(exc))
    st.stop()

data = stack.data
retailer_ids = data.retailer_ids()
if not retailer_ids:
    st.error("No retailers are present in the selected data release.")
    st.stop()

release = (core_path / "VERSION.txt").read_text(encoding="utf-8").strip()
st.markdown('<div class="eyebrow">Marico · Retail Sales Operations</div>', unsafe_allow_html=True)
title, badge = st.columns([4, 1])
with title:
    st.title("Retailer Order Desk")
    st.markdown("Capture a retailer order through a simulated outbound conversation.")
with badge:
    st.metric("Workspace", "LOCAL SIMULATION")

st.caption("Synthetic data only · Text channel · No telephony integration · No order is sent to a live OMS")

with st.sidebar:
    st.markdown("## Call setup")
    st.caption("Choose a synthetic retailer record to begin an outbound call.")
    selected_rid = st.selectbox(
        "Retailer record",
        retailer_ids,
        format_func=lambda rid: f"{rid} · {data.retailer(rid)['name']} · {data.retailer(rid)['city']}",
    )
    selected_retailer = data.retailer(selected_rid)
    is_dnc = bool(selected_retailer.get("dnc"))
    st.caption(f"Preferred language: **{selected_retailer.get('lang', 'not set')}**")
    if is_dnc:
        st.warning("This record is marked Do Not Call. The prototype will not start an outbound call.")
    call_live = st.session_state.get("call_session") is not None and not st.session_state.call_session.agent.state.ended
    if st.button("Start outbound call", type="primary", use_container_width=True, disabled=is_dnc or call_live):
        old = st.session_state.get("call_session")
        if old is not None and not old.agent.state.ended:
            old.finalize("restarted")
        session = CallSession(stack, ARTIFACTS, latency_csv=LATENCY, mode="text", running_clock=False)
        session.start(selected_rid)
        st.session_state.call_session = session
        st.rerun()
    if call_live:
        st.info("A call is active. End or clear it before starting another.")

    st.divider()
    st.markdown("### Runtime profile")
    st.write(f"**Release:** `{release}`")
    st.write("**NLU:** Rule based")
    st.write("**Response generation:** Templates")
    st.write("**ASR / TTS:** Disabled")
    st.write("**LLM / GPU:** Disabled")
    st.caption("These settings are intentional for the local CPU prototype.")

    st.divider()
    st.markdown("### Example retailer messages")
    st.code("हाँ, दस Parachute 500 ml भेजिए", language=None)
    st.code("Send 10 pieces", language=None)
    st.code("I need a callback tomorrow", language=None)

session = st.session_state.get("call_session")
active_rid = session.agent.rid if session and session.agent.rid else selected_rid
active_retailer = data.retailer(active_rid)
active_state = session.agent.state if session else None

metric_cols = st.columns(4)
metric_cols[0].metric("Agent status", "In call" if session and not active_state.ended else "Ready")
metric_cols[1].metric("Retailer", active_rid)
metric_cols[2].metric("Conversation phase", active_state.phase if active_state else "—")
metric_cols[3].metric("Draft value", f"₹{session.agent.order_snapshot()['total']:,.2f}" if session else "₹0.00")

live_tab, audit_tab, ops_tab = st.tabs(["Live call", "Call audit", "Operations"])

with live_tab:
    if session is None:
        st.info("Select a retailer in **Call setup** and start an outbound call to open the conversation workspace.")
    else:
        conversation_col, order_col = st.columns([1.55, 1], gap="large")
        with conversation_col:
            st.subheader("Conversation")
            st.caption(f"Call ID: `{active_state.call_id}` · Reply language: `{active_state.reply_lang}`")
            with st.container(height=470, border=True):
                for turn in session.turns:
                    if not turn.get("text"):
                        continue
                    role = "assistant" if turn["speaker"] == "agent" else "user"
                    with st.chat_message(role):
                        st.write(turn["text"])
                        if turn.get("raw_asr") and turn["raw_asr"] != turn["text"]:
                            st.caption(f"Raw transcript: {turn['raw_asr']}")
            if active_state.ended:
                st.success(f"Call closed · outcome: `{active_state.outcome or 'complete'}`")
            else:
                prompt = st.chat_input("Enter the retailer's next message…", key="retailer_message")
                if prompt:
                    try:
                        turn, _, _ = session.retailer_text(prompt)
                        if turn.ended:
                            session.finalize("ended")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Turn could not be processed: {exc}")

            end_col, clear_col = st.columns(2)
            if end_col.button("End call and save", use_container_width=True, disabled=active_state.ended):
                path = session.finalize("hangup")
                st.session_state.last_saved_call = str(path)
                st.rerun()
            if clear_col.button("Clear workspace", use_container_width=True):
                st.session_state.call_session = None
                st.rerun()
            if st.session_state.get("last_saved_call"):
                st.caption(f"Saved artifacts: `{st.session_state.last_saved_call}`")

        with order_col:
            st.subheader("Order capture")
            order = session.agent.order_snapshot()
            st.metric("Draft total", f"₹{order['total']:,.2f}", help="Calculated from the current draft; the order is not transmitted.")
            st.write(f"**Draft version:** {order.get('version', 0)}")
            st.write(f"**Customer confirmation:** {'Confirmed' if order.get('confirmed') else 'Pending'}")
            if order.get("lines"):
                st.dataframe(
                    pd.DataFrame(order["lines"])[["sku_id", "name", "qty", "unit", "unit_price", "value"]],
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "sku_id": "SKU",
                        "name": "Product",
                        "qty": st.column_config.NumberColumn("Quantity", format="%d"),
                        "unit_price": st.column_config.NumberColumn("Unit price", format="₹%.2f"),
                        "value": st.column_config.NumberColumn("Line total", format="₹%.2f"),
                    },
                )
            else:
                st.info("No products in the draft yet. The agent will add lines as the conversation proceeds.")
            with st.expander("Retailer record", expanded=False):
                st.write(f"**Name:** {active_retailer.get('name')}")
                st.write(f"**City:** {active_retailer.get('city')}")
                st.write(f"**Distributor:** {active_retailer.get('distributor_id')}")
                st.write(f"**Preferred brands:** {', '.join(active_retailer.get('preferred_brands', [])) or 'Not set'}")

with audit_tab:
    st.subheader("Call audit trail")
    if session is None:
        st.info("Start a call to inspect its transcript and tool activity.")
    else:
        st.caption(f"Call ID: `{active_state.call_id}` · Retailer: `{active_rid}` · Outcome: `{active_state.outcome or 'in progress'}`")
        rows = session_rows(session)
        st.dataframe(rows, hide_index=True, use_container_width=True, column_config={"message": st.column_config.TextColumn("Message", width="large")})
        with st.expander("Tool trace", expanded=False):
            trace = session.agent.tools.trace_for(active_state.call_id)
            safe_trace = [{k: (str(v)[:500] if k == "result" else v) for k, v in item.items()} for item in trace]
            st.json(safe_trace)
        with st.expander("Current order payload", expanded=False):
            st.json(session.agent.order_snapshot())

with ops_tab:
    st.subheader("Operations overview")
    st.caption("Recent local call artifacts written by this prototype.")
    calls = recent_calls()
    if calls:
        st.dataframe(
            [{"Call ID": row["call_id"], "Saved at": row["saved_at"]} for row in calls],
            hide_index=True,
            use_container_width=True,
        )
        for row in calls[:5]:
            with st.expander(row["call_id"]):
                st.markdown(row["summary"])
    else:
        st.info("No completed calls saved yet.")
    with st.expander("System configuration", expanded=False):
        st.json(
            {
                "core_release": release,
                "core_directory": str(core_path),
                "agent_modes": stack.versions,
                "data_scope": "synthetic workbook",
                "channel": "text",
                "order_destination": "local prototype only",
                "artifact_directory": str(ARTIFACTS),
            }
        )

st.divider()
st.caption("Marico Order Desk · Local prototype · Synthetic data · Not connected to production systems")
