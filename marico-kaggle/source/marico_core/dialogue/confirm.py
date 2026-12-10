"""Yes / no / hedged classification from per-language lexicons (§9.5: lexicon first, hedges = not confirmed)."""
from __future__ import annotations

import functools
from typing import Optional

from ..config import load_yaml
from ..textutil import normalize

NEUTRAL_YES = ["koi baat nahi", "koi baat nahin", "koi problem nahi", "no problem", "dikkat nahi", "कोई बात नहीं",
               "कोई दिक्कत नहीं"]


@functools.lru_cache(maxsize=None)
def _lex(lang: str) -> dict:
    y = load_yaml("data/lexicons/yes_no.yaml")
    out = {"yes": [], "no": [], "hedge": [], "softener_after": []}
    for code in dict.fromkeys([lang, "en", "hi"]):
        for k in out:
            out[k] += [normalize(str(w)) for w in (y.get(code) or {}).get(k, [])]
    for k in out:
        out[k] = sorted(set(out[k]), key=lambda s: -len(s))
    return out


def classify(text: str, lang: str = "hi") -> Optional[str]:
    """-> 'yes' | 'no' | 'hedged' | None"""
    t = f" {normalize(text)} "
    lex = _lex(lang)
    for p in NEUTRAL_YES:
        t = t.replace(f" {normalize(p)} ", " __ok__ ")
    found = {"yes": False, "no": False, "hedge": False}
    # softener 'na' after a verb ("bhej do na") is not a denial
    for v in lex["softener_after"]:
        for neg in ("na", "naa", "ना"):
            t = t.replace(f" {v} {neg} ", f" {v} ")
    for kind in ("hedge", "no", "yes"):
        for w in lex[kind]:
            if f" {w} " in t:
                found[kind] = True
                t = t.replace(f" {w} ", " ")
    if " __ok__ " in t:
        found["yes"] = True
    if found["hedge"]:
        return "hedged"
    if found["yes"] and found["no"]:
        return "hedged"
    if found["yes"]:
        return "yes"
    if found["no"]:
        return "no"
    return None
