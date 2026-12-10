"""CPU speech stand-ins so the whole agent runs without a GPU (design decision D5)."""
from __future__ import annotations

import json
import pathlib
from typing import Dict, Optional


class StubASR:
    """Returns a transcript for an audio file from a sidecar .txt/.json or a mapping; or passes text through."""
    name = "stub-asr"

    def __init__(self, mapping: Optional[Dict[str, str]] = None, default_conf: float = 0.95):
        self.mapping = mapping or {}
        self.default_conf = default_conf

    def transcribe(self, audio, lang: Optional[str] = None) -> dict:
        if isinstance(audio, dict) and "text" in audio:
            return {"text": audio["text"], "lang": lang, "confidence": audio.get("confidence", self.default_conf),
                    "engine": self.name, "rtf": 0.0}
        p = pathlib.Path(str(audio))
        text = self.mapping.get(p.name)
        for side in (p.with_suffix(".txt"), p.with_suffix(".json")):
            if text is None and side.exists():
                raw = side.read_text(encoding="utf-8")
                text = json.loads(raw).get("text") if side.suffix == ".json" else raw.strip()
        return {"text": text or "", "lang": lang, "confidence": self.default_conf if text else 0.0, "engine": self.name,
                "rtf": 0.0}


class StubTTS:
    """Produces silence of plausible duration (for timing / artefact plumbing on CPU)."""
    name = "stub-tts"
    sample_rate = 16000

    def synthesize(self, text: str, lang: str = "hi"):
        import numpy as np
        dur = max(0.4, 0.06 * len(text or ""))
        return np.zeros(int(self.sample_rate * dur), dtype="float32"), self.sample_rate
