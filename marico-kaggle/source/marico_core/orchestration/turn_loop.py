"""Batch turn loop: plays a scripted retailer (text or synthesised audio through a phone channel) against the agent.

Used for the committed NB06 run (golden paths with real ASR/TTS) and by NB07 for the audio subset.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..dialogue.testkit import ScriptedRetailer
from ..speech import telephony_sim
from .session import CallSession

RETAILER_VOICE_LANG = {"hi": "hi", "en": "en", "ta": "ta"}


def run_call(stack, scenario: dict, artifacts_dir, latency_csv=None, audio: bool = True, retailer_tts=None,
             snr_db: Optional[float] = 20, max_turns: int = 25, seed: int = 0):
    """Returns (session, call_dir). If `audio` and ASR/TTS are loaded, the retailer's lines are synthesised with a
    different speaker, passed through the telephony channel, then recognised by the agent's ASR."""
    mode = "audio" if (audio and stack.asr is not None and (retailer_tts or stack.tts) is not None) else "text"
    sess = CallSession(stack, artifacts_dir, latency_csv, clock_now=scenario.get("clock_now_ist"), mode=mode)
    sim = ScriptedRetailer(scenario.get("turns") or [], scenario.get("auto_responses"))
    turn, _ = sess.start(scenario.get("retailer_id"), mode=scenario.get("mode"))
    n = 0
    while not turn.ended and n < max_turns:
        r = sim.reply(turn)
        if r is None:
            break
        n += 1
        if mode == "audio":
            lang = r.get("lang") or sess.agent.state.reply_lang
            tts = retailer_tts or stack.tts
            res = tts.synthesize(r["say"], lang if lang in ("hi", "en", "ta", "te", "kn", "ml", "gu", "mr", "bn", "or", "as") else "hi")
            x = telephony_sim.phone_channel(res["audio"], 16000, snr_db=snr_db, seed=seed + n)
            turn, _, _ = sess.retailer_audio(x, 16000)
        else:
            turn, _, _ = sess.retailer_text(r["say"])
    d = sess.finalize("hangup")
    return sess, d
