"""ASR router: IndicConformer (Indic languages) + faster-whisper (English / LID / fallback).

Confidence gating happens in the dialogue manager: below the threshold the agent asks to repeat - it never guesses.
"""
from __future__ import annotations

import re
import time
from typing import Dict, Optional

import numpy as np

from ..textutil import dominant_script

SCRIPT_OF = {"hi": "deva", "mr": "deva", "ta": "taml", "te": "telu", "kn": "knda", "ml": "mlym", "gu": "gujr", "bn": "beng",
             "as": "beng", "or": "orya", "en": "latn"}


class IndicConformerASR:
    name = "indic-conformer"

    def __init__(self, path: str, device: str = "cuda", decoding: str = "ctc"):
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(path, trust_remote_code=True)
        try:
            self.model = self.model.to(device)
        except Exception:
            pass
        self.decoding = decoding

    def transcribe(self, x: np.ndarray, sr: int = 16000, lang: str = "hi") -> dict:
        import torch
        t0 = time.perf_counter()
        wav = torch.from_numpy(np.asarray(x, dtype=np.float32)).unsqueeze(0)
        text = self.model(wav, lang, self.decoding)
        if isinstance(text, (list, tuple)):
            text = text[0]
        dt = time.perf_counter() - t0
        text = str(text or "").strip()
        script_ok = dominant_script(text) == SCRIPT_OF.get(lang) if text else False
        conf = 0.0 if not text else (0.85 if script_ok else 0.5)
        return {"text": text, "lang": lang, "confidence": conf, "engine": self.name, "rtf": dt / max(1e-6, len(x) / sr),
                "ms": dt * 1000}


class WhisperASR:
    name = "faster-whisper"

    def __init__(self, path: str, device: str = "cuda", compute_type: str = "float16"):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(path, device=device, compute_type=compute_type)

    def detect_language(self, x: np.ndarray):
        try:
            lang, prob, _ = self.model.detect_language(np.asarray(x, dtype=np.float32))
            return lang, float(prob)
        except Exception:
            segs, info = self.model.transcribe(np.asarray(x, dtype=np.float32), beam_size=1, without_timestamps=True)
            return info.language, float(info.language_probability)

    def transcribe(self, x: np.ndarray, sr: int = 16000, lang: Optional[str] = None) -> dict:
        t0 = time.perf_counter()
        segs, info = self.model.transcribe(np.asarray(x, dtype=np.float32), language=lang, beam_size=1,
                                           vad_filter=False, condition_on_previous_text=False, without_timestamps=True)
        segs = list(segs)
        text = " ".join(s.text.strip() for s in segs).strip()
        lp = np.mean([s.avg_logprob for s in segs]) if segs else -5.0
        nsp = np.mean([s.no_speech_prob for s in segs]) if segs else 1.0
        conf = float(np.clip(np.exp(lp) * (1 - nsp), 0, 1)) if text else 0.0
        dt = time.perf_counter() - t0
        return {"text": text, "lang": info.language, "lang_prob": float(info.language_probability), "confidence": conf,
                "engine": self.name, "rtf": dt / max(1e-6, len(x) / sr), "ms": dt * 1000}


class ASRRouter:
    """Route by the expected language; for Tier-1 calls, a quick Whisper LID catches Hindi<->English switches."""

    def __init__(self, indic: Optional[IndicConformerASR] = None, whisper: Optional[WhisperASR] = None,
                 indic_langs=("hi", "ta", "te", "kn", "ml", "gu", "mr", "bn", "or", "as"), lid_switch_prob: float = 0.6):
        self.indic, self.whisper = indic, whisper
        self.indic_langs = set(indic_langs)
        self.lid_switch_prob = lid_switch_prob
        self.name = "router(" + ",".join(n for n, e in (("indic", indic), ("whisper", whisper)) if e) + ")"

    def transcribe(self, x: np.ndarray, sr: int = 16000, expected_lang: str = "hi") -> dict:
        t0 = time.perf_counter()
        lang = expected_lang
        lid = None
        if self.whisper is not None and expected_lang in ("hi", "en", "mr", "gu", "bn"):
            lid = self.whisper.detect_language(x)
            if lid[0] == "en" and lid[1] >= self.lid_switch_prob:
                lang = "en"
            elif lid[0] == "hi" and expected_lang == "en" and lid[1] >= self.lid_switch_prob:
                lang = "hi"
        if lang != "en" and self.indic is not None and lang in self.indic_langs:
            out = self.indic.transcribe(x, sr, lang)
        elif self.whisper is not None:
            out = self.whisper.transcribe(x, sr, None if lang == "en" and expected_lang != "en" else lang)
        elif self.indic is not None:
            out = self.indic.transcribe(x, sr, lang if lang in self.indic_langs else "hi")
        else:
            raise RuntimeError("no ASR engine loaded")
        out["lid"] = lid
        out["total_ms"] = (time.perf_counter() - t0) * 1000
        return out
