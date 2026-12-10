"""TTS: Indic Parler-TTS with a FIXED speaker description per language (voice consistency) + MMS-TTS fallback.

MMS-TTS checkpoints are CC-BY-NC (non-commercial) - fine for this prototype, flagged in model_cards_and_licences.md.
"""
from __future__ import annotations

import pathlib
import time
from typing import Dict, Optional

import numpy as np

from .textnorm import normalize_for_tts, split_sentences

SPEAKERS = {"hi": "Divya", "en": "Mary", "ta": "Jaya", "te": "Lalitha", "kn": "Anu", "ml": "Anjali", "gu": "Neha",
            "mr": "Sunita", "bn": "Aditi", "or": "Debjani", "as": "Sita"}
RETAILER_SPEAKERS = {"hi": "Rohit", "en": "Thoma", "ta": "Jaya", "te": "Prakash", "kn": "Suresh", "ml": "Harish",
                     "gu": "Yash", "mr": "Sanjay", "bn": "Arjun", "or": "Manas", "as": "Amit"}
DESCRIPTION = ("{name}'s voice is warm and friendly, speaking at a moderate pace with a clear, close-sounding recording "
               "and no background noise.")


class ParlerTTS:
    name = "indic-parler-tts"

    def __init__(self, path: str, description_tokenizer: Optional[str] = None, device: str = "cuda:0", fp16: bool = False):
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer
        dtype = torch.float16 if fp16 else torch.float32
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(path, torch_dtype=dtype).to(device)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.dtok = AutoTokenizer.from_pretrained(description_tokenizer or self.model.config.text_encoder._name_or_path)
        self.device = device
        self.sample_rate = self.model.config.sampling_rate
        self._desc_cache: Dict[str, object] = {}

    def synthesize(self, text: str, lang: str = "hi", speaker: Optional[str] = None):
        import torch
        desc = DESCRIPTION.format(name=speaker or SPEAKERS.get(lang, "Mary"))
        if desc not in self._desc_cache:
            self._desc_cache[desc] = self.dtok(desc, return_tensors="pt").to(self.device)
        d = self._desc_cache[desc]
        p = self.tok(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            gen = self.model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                                      prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask)
        return gen.float().cpu().numpy().squeeze().astype(np.float32), self.sample_rate


class MMSTTS:
    name = "mms-tts"

    def __init__(self, root: str, device: str = "cuda:0", langs=None):
        import torch
        from transformers import AutoTokenizer, VitsModel
        self.models, self.toks = {}, {}
        self.device = device
        for d in sorted(pathlib.Path(root).iterdir()):
            if d.is_dir() and (langs is None or d.name in langs):
                self.models[d.name] = VitsModel.from_pretrained(str(d)).to(device).eval()
                self.toks[d.name] = AutoTokenizer.from_pretrained(str(d))
        self.sample_rate = next(iter(self.models.values())).config.sampling_rate if self.models else 16000
        self._torch = torch

    def synthesize(self, text: str, lang: str = "hi", speaker: Optional[str] = None):
        if lang not in self.models:
            raise KeyError(f"no MMS voice for {lang}")
        inputs = self.toks[lang](text, return_tensors="pt").to(self.device)
        with self._torch.no_grad():
            wav = self.models[lang](**inputs).waveform
        return wav.float().cpu().numpy().squeeze().astype(np.float32), self.sample_rate


class TTSRouter:
    """Per-language engine choice (from model_registry / NB05 decisions), sentence-level synthesis, phrase cache."""

    def __init__(self, engines: Dict[str, object], routes: Dict[str, str], cache=None, target_sr: int = 16000,
                 speakers: Optional[Dict[str, str]] = None):
        self.engines, self.routes, self.cache, self.target_sr = engines, routes, cache, target_sr
        self.speakers = speakers or {}
        self.name = "tts-router(" + ",".join(engines) + ")"

    def engine_for(self, lang: str):
        name = self.routes.get(lang) or self.routes.get("default")
        if name in self.engines:
            return name, self.engines[name]
        for n, e in self.engines.items():
            return n, e
        raise RuntimeError("no TTS engine")

    def synthesize(self, text: str, lang: str = "hi") -> dict:
        from .audio_io import resample, silence
        t0 = time.perf_counter()
        chunks, hits, first_ms = [], 0, None
        for sent in split_sentences(text) or [text]:
            audio = self.cache.get(sent, lang) if self.cache else None
            if audio is not None:
                hits += 1
            else:
                name, eng = self.engine_for(lang)
                a, sr = eng.synthesize(normalize_for_tts(sent, lang), lang, speaker=self.speakers.get(lang))
                audio = resample(a, sr, self.target_sr)
            if first_ms is None:
                first_ms = (time.perf_counter() - t0) * 1000
            chunks += [audio, silence(0.15, self.target_sr)]
        x = np.concatenate(chunks) if chunks else silence(0.2, self.target_sr)
        dt = time.perf_counter() - t0
        return {"audio": x, "sr": self.target_sr, "ms": dt * 1000, "first_chunk_ms": first_ms or 0.0,
                "rtf": dt / max(1e-6, len(x) / self.target_sr), "cache_hits": hits}


class StubTTSRouter:
    name = "stub-tts"

    def synthesize(self, text: str, lang: str = "hi") -> dict:
        from .stubs import StubTTS
        a, sr = StubTTS().synthesize(text, lang)
        return {"audio": a, "sr": sr, "ms": 0.0, "first_chunk_ms": 0.0, "rtf": 0.0, "cache_hits": 0}
