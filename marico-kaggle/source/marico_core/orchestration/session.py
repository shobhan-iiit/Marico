"""One simulated call: dialogue manager + speech, with per-call artefacts under artifacts/calls/<call_id>/."""
from __future__ import annotations

import json
import pathlib
import time
from typing import Optional

import numpy as np

from ..speech.audio_io import resample, save, silence
from . import logging as clog


class CallSession:
    def __init__(self, stack, artifacts_dir, latency_csv=None, clock_now: Optional[str] = None, mode: str = "text",
                 running_clock: bool = False):
        self.stack = stack
        self.root = pathlib.Path(artifacts_dir)
        self.agent = stack.new_agent(self.root / "_runs", clock_now=clock_now, running_clock=running_clock)
        self.latency_csv = latency_csv
        self.mode = mode
        self.audio = []                       # (speaker, np.ndarray@16k)
        self.call_dir = None
        self.turns = []

    # ------------------------------------------------------------------------------------------
    def _speak(self, turn) -> dict:
        tts = self.stack.tts
        if tts is None or not turn.text:
            return {"audio": None, "ms": 0.0, "first_chunk_ms": 0.0, "cache_hits": 0}
        parts = (turn.nlg or {}).get("parts") or [{"text": turn.text, "lang": turn.lang}]
        chunks, ms, first, hits = [], 0.0, None, 0
        for p in parts:
            r = tts.synthesize(p["text"], p.get("lang", turn.lang))
            chunks.append(r["audio"])
            ms += r["ms"]
            hits += r.get("cache_hits", 0)
            first = r["first_chunk_ms"] if first is None else first
        a = np.concatenate(chunks) if chunks else silence(0.2)
        self.audio.append(("agent", a))
        return {"audio": a, "ms": ms, "first_chunk_ms": first or 0.0, "cache_hits": hits}

    def _record(self, speaker, text, turn=None, extra=None):
        rec = {"speaker": speaker, "text": text, "ts": self.agent.clock.now().isoformat(timespec="seconds")}
        if turn is not None:
            rec.update({"acts": turn.act_names, "lang": turn.lang, "phase": turn.phase, "pending": turn.pending,
                        "events": [e["kind"] for e in turn.events]})
        rec.update(extra or {})
        self.turns.append(rec)
        return rec

    def start(self, retailer_id: Optional[str] = None, mode: Optional[str] = None):
        turn = self.agent.start_call(retailer_id, mode=mode)
        self.call_dir = self.root / self.agent.state.call_id
        sp = self._speak(turn)
        self._record("agent", turn.text, turn)
        return turn, sp

    def retailer_text(self, text: str, asr: Optional[dict] = None, audio_s: float = 0.0, vad_ms: float = 0.0):
        t0 = time.perf_counter()
        conf = (asr or {}).get("confidence", 1.0)
        lang = (asr or {}).get("lang")
        turn = self.agent.handle(text, asr_conf=conf, asr_lang=lang)
        dm_ms = (time.perf_counter() - t0) * 1000
        nlu_ms = ((turn.nlu or {}).get("llm") or {}).get("ms", 0.0)
        sp = self._speak(turn)
        self._record("retailer", text, extra={"raw_asr": (asr or {}).get("text"), "asr_conf": conf,
                                              "asr_engine": (asr or {}).get("engine"), "lid": (asr or {}).get("lid")})
        self._record("agent", turn.text, turn)
        row = {"call_id": self.agent.state.call_id, "turn_no": self.agent.state.turn_no, "mode": self.mode,
               "lang": turn.lang, "audio_s": round(audio_s, 2), "vad_ms": round(vad_ms, 1),
               "asr_ms": round((asr or {}).get("total_ms", (asr or {}).get("ms", 0.0)), 1), "nlu_ms": round(nlu_ms, 1),
               "dm_nlg_ms": round(dm_ms - nlu_ms, 1), "tts_ms": round(sp["ms"], 1),
               "tts_first_chunk_ms": round(sp["first_chunk_ms"], 1), "asr_conf": round(conf, 3),
               "asr_engine": (asr or {}).get("engine", "text"), "llm_used": bool((turn.nlu or {}).get("llm", {}).get("ok")),
               "tts_cache_hits": sp["cache_hits"]}
        row["total_ms"] = round(row["vad_ms"] + row["asr_ms"] + dm_ms + row["tts_first_chunk_ms"], 1)
        if self.latency_csv:
            clog.latency_row(self.latency_csv, row)
        return turn, sp, row

    def retailer_audio(self, x: np.ndarray, sr: int = 16000):
        from ..speech.vad import trim
        x = resample(np.asarray(x, dtype=np.float32), sr, 16000)
        self.audio.append(("retailer", x))
        t0 = time.perf_counter()
        seg = trim(x, 16000, self.stack.vad) if self.stack.vad else x
        vad_ms = (time.perf_counter() - t0) * 1000
        if self.stack.asr is None:
            raise RuntimeError("no ASR loaded - use retailer_text()")
        if len(seg) < 1600:
            asr = {"text": "", "confidence": 0.0, "lang": self.agent.state.reply_lang, "engine": "vad", "ms": 0.0}
        else:
            asr = self.stack.asr.transcribe(seg, 16000, expected_lang=self.agent.state.reply_lang)
        return self.retailer_text(asr["text"], asr=asr, audio_s=len(x) / 16000, vad_ms=vad_ms)

    # ------------------------------------------------------------------------------------------
    def finalize(self, reason: str = "hangup") -> pathlib.Path:
        summ = self.agent.end_call(reason)
        d = self.call_dir or (self.root / self.agent.state.call_id)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "transcript.jsonl", "w", encoding="utf-8") as f:
            for t in self.turns:
                f.write(json.dumps(t, ensure_ascii=False, default=str) + "\n")
        if self.audio:
            pieces = []
            for _, a in self.audio:
                pieces += [a, silence(0.3)]
            save(d / "call_audio.wav", np.concatenate(pieces), 16000)
        json.dump(self.agent.state.order or {"status": summ["order_status"], "draft": summ["draft"]},
                  open(d / "order.json", "w"), ensure_ascii=False, indent=1, default=str)
        json.dump(self.agent.tools.trace_for(self.agent.state.call_id), open(d / "tool_trace.json", "w"),
                  ensure_ascii=False, indent=1, default=str)
        md = [f"# Call {summ['call_id']}", "", f"- retailer: {summ['retailer_id']}  · outcome: **{summ['outcome']}** · "
              f"order: {summ['order_id'] or '-'} ({summ['order_status']})", f"- languages: {summ['languages']}",
              f"- models: {self.stack.versions}", f"- follow-ups: {summ['follow_ups']}", "", "## Transcript", ""]
        for t in self.turns:
            raw = f"  _(ASR: {t['raw_asr']!r}, conf {t.get('asr_conf')})_" if t.get("raw_asr") else ""
            md.append(f"- **{t['speaker']}**: {t['text']}{raw}")
        (d / "summary.md").write_text("\n".join(md), encoding="utf-8")
        return d
