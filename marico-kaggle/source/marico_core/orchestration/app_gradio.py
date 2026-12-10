"""Minimal Gradio demo app (Plan A live mic · Plan B file-driven · Plan C replay + text chat).

Panels: transcript with RAW ASR text + correction box, live order state, retailer context card (post-verification),
stock checks / tool trace, follow-up queue. "Surprise me" draws three random scenarios for the evaluator.
"""
from __future__ import annotations

import json
import pathlib
import random
from typing import Optional

import numpy as np

SURPRISES = [
    "Retailer switches from Hindi to English mid-call", "Asks for an out-of-stock product (try Saffola Gold for R043)",
    "Complains that the last order came with the wrong quantity", "Changes an order quantity midway (10 -> 15)",
    "Asks for 2 boxes instead of pieces", "Refuses to order but agrees to a callback", "Asks for a discount",
    "Asks to speak to a human", "Says 'don't call me again'", "Asks 'are you a robot?'", "Asks what another shop ordered",
    "Orders more than the distributor has in stock (R022, Parachute 500 ml)", "Says 'Parachute small bottle'",
    "Says 'send a few more than last time'", "Says the stock is full and mentions a competitor scheme"]


def _chat_cls(gr):
    try:
        return gr.Chatbot(type="messages", height=420, label="Transcript (agent / retailer; raw ASR in italics)")
    except TypeError:
        return gr.Chatbot(height=420, label="Transcript")


def build_app(stack, artifacts_dir="/kaggle/working/artifacts/live", latency_csv="/kaggle/working/reports/turn_latency_live.csv"):
    import gradio as gr

    from .session import CallSession
    data = stack.data
    choices = [f"{r['retailer_id']} · {r['name']}, {r['city']} ({r['lang']})" + (" · DNC" if r["dnc"] else "")
               for r in (data.retailer(x) for x in data.retailer_ids())]
    calls_root = pathlib.Path(artifacts_dir)

    def _msgs(sess):
        out = []
        for t in sess.turns:
            if t["speaker"] == "agent":
                if t["text"]:
                    out.append({"role": "assistant", "content": t["text"]})
            else:
                raw = t.get("raw_asr")
                extra = f"\n\n_ASR raw: {raw} (conf {t.get('asr_conf', 1):.2f})_" if raw is not None and raw != t["text"] else ""
                out.append({"role": "user", "content": (t["text"] or "…") + extra})
        return out

    def _panels(sess, sp=None):
        a = sess.agent
        st = a.state
        order = a.order_snapshot()
        ctx = {}
        if st.verified and a.rid:
            r = data.retailer(a.rid)
            ctx = {"retailer": f"{a.rid} · {r['name']}, {r['city']}", "segment": r["segment"], "window": r["window"],
                   "distributor": r["distributor_id"], "preferred_brands": r["preferred_brands"],
                   "cross_sell_label": r["cross_sell_label"],
                   "last_orders": [f"{data.sku(h['sku_id'])['short_name']}: {h['last_qty']} on {h['order_date']}"
                                   for h in sorted(data.history_rows(a.rid), key=lambda h: h["days_since"])[:5]]}
        elif a.rid:
            ctx = {"retailer": "not verified yet - only shop name + city may be disclosed"}
        trace = [{k: t[k] for k in ("tool", "args", "ok", "ms")} | {"result": str(t["result"])[:160]}
                 for t in a.tools.trace_for(st.call_id)][-12:]
        fu = {k: v for k, v in st.follow_ups.items() if v}
        status = f"phase **{st.phase}** · reply language **{st.reply_lang}** · pending `{st.pending.kind if st.pending else '-'}`" \
                 f" · models: {stack.versions}"
        audio = (16000, (sp["audio"] * 32767).astype(np.int16)) if sp and sp.get("audio") is not None else None
        raw = next((t.get("raw_asr") for t in reversed(sess.turns) if t["speaker"] == "retailer"), "") or ""
        return (_msgs(sess), order, ctx, trace, fu, status, audio, raw)

    def start(sel, contact_id, spoken_mode, clock, sess):
        if sess is not None and not sess.agent.state.ended:
            sess.finalize("restarted")
        sess = CallSession(stack, calls_root, latency_csv, clock_now=clock or None, mode="live", running_clock=True)
        rid = None
        if not spoken_mode:
            if contact_id:
                rid = data.by_contact(contact_id)
            if rid is None and sel:
                rid = sel.split(" · ")[0]
        turn, sp = sess.start(rid, mode=None if rid else "identify")
        return (sess,) + _panels(sess, sp)

    def on_audio(audio, sess):
        if sess is None or audio is None:
            return (sess,) + ((None,) * 8)
        sr, x = audio
        x = x.astype(np.float32) / (32768.0 if x.dtype == np.int16 else 1.0)
        if x.ndim == 2:
            x = x.mean(axis=1)
        if stack.asr is None:
            return (sess,) + _panels(sess)
        turn, sp, _ = sess.retailer_audio(x, sr)
        if turn.ended:
            sess.finalize("ended")
        return (sess,) + _panels(sess, sp)

    def on_text(text, sess):
        if sess is None or not (text or "").strip():
            return (sess,) + _panels(sess) if sess else (sess,) + ((None,) * 8)
        turn, sp, _ = sess.retailer_text(text)
        if turn.ended:
            sess.finalize("ended")
        return (sess,) + _panels(sess, sp)

    def end(sess):
        if sess is None:
            return "no call"
        d = sess.finalize("hangup")
        return f"Call saved to {d}"

    def surprise():
        return "\n".join(f"{i + 1}. {s}" for i, s in enumerate(random.sample(SURPRISES, 3)))

    def replay_list():
        return sorted(str(p.name) for p in calls_root.glob("CALL-*")) + \
            sorted(str(p) for p in pathlib.Path("/kaggle/input").rglob("artifacts/calls/CALL-*"))[:30]

    def replay(name):
        p = pathlib.Path(name) if name and name.startswith("/") else calls_root / (name or "")
        if not (p / "summary.md").exists():
            return "not found", None
        audio = None
        if (p / "call_audio.wav").exists():
            from ..speech.audio_io import load
            a, sr = load(p / "call_audio.wav")
            audio = (sr, (a * 32767).astype(np.int16))
        return (p / "summary.md").read_text(encoding="utf-8"), audio

    with gr.Blocks(title="Marico AI telecalling agent - prototype") as app:
        gr.Markdown("## Marico AI telecalling agent — simulated outbound call (synthetic data, no real telephony)")
        sess = gr.State(None)
        with gr.Row():
            sel = gr.Dropdown(choices, value=choices[21] if len(choices) > 21 else None, label="Retailer (campaign queue)")
            contact = gr.Textbox(label="…or contact ID (TEST-00xx)")
            spoken = gr.Checkbox(label="Spoken identification (agent asks shop name + city)")
            clock = gr.Textbox(value="2026-11-20T12:20:00+05:30", label="Scenario clock (IST)")
            btn_start = gr.Button("Start call", variant="primary")
        status = gr.Markdown()
        with gr.Row():
            with gr.Column(scale=3):
                chat = _chat_cls(gr)
                agent_audio = gr.Audio(label="Agent voice", autoplay=True, type="numpy", interactive=False)
                mic = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Plan A: speak · Plan B: upload a clip")
                with gr.Row():
                    txt = gr.Textbox(label="Text fallback / correction (typed text replays the turn)", scale=4)
                    btn_txt = gr.Button("Send", scale=1)
                raw_asr = gr.Textbox(label="Last raw ASR transcript (copy into the box above to correct)", interactive=False)
                with gr.Row():
                    btn_end = gr.Button("End call / save artefacts")
                    end_msg = gr.Markdown()
            with gr.Column(scale=2):
                order = gr.JSON(label="Live order state (versioned draft)")
                ctxp = gr.JSON(label="Retailer context (after verification only)")
                trace = gr.JSON(label="Tool trace (stock checks, pricing, orders)")
                fu = gr.JSON(label="Follow-up queue (callbacks, complaints, escalations, DNC, insights)")
                surprise_box = gr.Textbox(label="Surprise me - three random scenarios", lines=3)
                gr.Button("Surprise me").click(surprise, outputs=surprise_box)
        with gr.Accordion("Plan C - replay a saved call", open=False):
            rl = gr.Dropdown(choices=replay_list(), label="Saved calls")
            gr.Button("Refresh list").click(lambda: gr.update(choices=replay_list()), outputs=rl)
            rmd, raud = gr.Markdown(), gr.Audio(type="numpy", interactive=False)
            rl.change(replay, inputs=rl, outputs=[rmd, raud])
        outs = [sess, chat, order, ctxp, trace, fu, status, agent_audio, raw_asr]
        btn_start.click(start, inputs=[sel, contact, spoken, clock, sess], outputs=outs)
        mic.stop_recording(on_audio, inputs=[mic, sess], outputs=outs)
        mic.upload(on_audio, inputs=[mic, sess], outputs=outs)
        btn_txt.click(on_text, inputs=[txt, sess], outputs=outs).then(lambda: "", outputs=txt)
        txt.submit(on_text, inputs=[txt, sess], outputs=outs).then(lambda: "", outputs=txt)
        btn_end.click(end, inputs=sess, outputs=end_msg)
    return app
