"""Phrase cache: pre-synthesised audio for static phrases (template acts without slots, fillers).

Built in NB05 and shipped in `marico-models-speech` v2 as phrase_cache/<lang>/*.wav + phrase_manifest.json.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
from typing import Dict, Iterable, List, Optional

import numpy as np

from ..config import load_yaml
from .audio_io import load, save


def key(text: str, lang: str) -> str:
    t = re.sub(r"\s+", " ", (text or "").strip())
    return hashlib.sha1(f"{lang}|{t}".encode("utf-8")).hexdigest()[:16]


class PhraseCache:
    def __init__(self, root, sr: int = 16000):
        self.root = pathlib.Path(root)
        self.sr = sr
        mf = self.root.parent / "phrase_manifest.json" if self.root.name == "phrase_cache" else self.root / "phrase_manifest.json"
        self.manifest_path = mf
        self.manifest: Dict[str, dict] = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
        self._mem: Dict[str, np.ndarray] = {}

    def get(self, text: str, lang: str) -> Optional[np.ndarray]:
        k = key(text, lang)
        if k in self._mem:
            return self._mem[k]
        rec = self.manifest.get(k)
        if not rec:
            return None
        p = self.root / rec["file"]
        if not p.exists():
            return None
        a, _ = load(p, self.sr)
        self._mem[k] = a
        return a

    def put(self, text: str, lang: str, audio: np.ndarray, engine: str = "") -> str:
        k = key(text, lang)
        rel = f"{lang}/{k}.wav"
        (self.root / lang).mkdir(parents=True, exist_ok=True)
        save(self.root / rel, audio, self.sr)
        self.manifest[k] = {"file": rel, "lang": lang, "text": text, "engine": engine}
        self._mem[k] = audio
        return k

    def save_manifest(self) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(self.manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    def warm(self, langs: Iterable[str]) -> int:
        n = 0
        for k, rec in self.manifest.items():
            if rec["lang"] in set(langs):
                n += self.get(rec["text"], rec["lang"]) is not None
        return n


def static_phrases(langs: Iterable[str]) -> Dict[str, List[str]]:
    """Template texts without slots + phrase_bank fillers, per language."""
    t = load_yaml("data/templates/nlg_templates.yaml")
    bank = load_yaml("data/templates/phrase_bank.yaml") or {}
    out = {}
    for lang in langs:
        L = t.get(lang) or {}
        from .textnorm import split_sentences
        phrases = [s for k, v in L.items() if not k.startswith("_") and isinstance(v, str) and "{" not in v
                   for s in split_sentences(v)]
        phrases += list((bank.get(lang) or {}).get("fillers", []))
        out[lang] = sorted(set(phrases))
    return out
