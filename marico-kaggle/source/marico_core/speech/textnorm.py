"""Text normalisation for TTS: numbers -> words (hi, en), Rs amounts, brand transliteration, order ids."""
from __future__ import annotations

import functools
import re

from ..config import load_yaml

EN_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen " \
          "eighteen nineteen".split()
EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def en_words(n: int) -> str:
    if n < 20:
        return EN_ONES[n]
    if n < 100:
        return EN_TENS[n // 10] + ("" if n % 10 == 0 else " " + EN_ONES[n % 10])
    if n < 1000:
        return EN_ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + en_words(n % 100))
    if n < 100000:
        return en_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + en_words(n % 1000))
    if n < 10000000:
        return en_words(n // 100000) + " lakh" + ("" if n % 100000 == 0 else " " + en_words(n % 100000))
    return str(n)


@functools.lru_cache(maxsize=1)
def _hi_map():
    words = load_yaml("data/lexicons/number_words.yaml")["hi"]["words"]
    out = {}
    for w, v in words.items():
        if re.search(r"[ऀ-ॿ]", str(w)) and int(v) not in out:
            out[int(v)] = str(w)
    return out


def hi_words(n: int) -> str:
    m = _hi_map()
    if n in m and n < 100:
        return m[n]
    if n < 100:
        return str(n)
    if n < 1000:
        return m[n // 100] + " सौ" + ("" if n % 100 == 0 else " " + hi_words(n % 100))
    if n < 100000:
        return hi_words(n // 1000) + " हज़ार" + ("" if n % 1000 == 0 else " " + hi_words(n % 1000))
    if n < 10000000:
        return hi_words(n // 100000) + " लाख" + ("" if n % 100000 == 0 else " " + hi_words(n % 100000))
    return str(n)


@functools.lru_cache(maxsize=1)
def _lex():
    return load_yaml("data/lexicons/tts_lexicon.yaml")


def normalize_for_tts(text: str, lang: str) -> str:
    t = text
    t = re.sub(r"ORD-\d{8}-R\d{3}-(\d{4})", lambda m: f"ORD {int(m.group(1))}", t)
    t = re.sub(r"TEST-(\d{4})", lambda m: f"TEST {int(m.group(1))}", t)
    lex = _lex().get(lang) or {}
    for k in sorted(lex, key=len, reverse=True):
        t = re.sub(rf"(?<![A-Za-z]){re.escape(k)}(?![A-Za-z])", lex[k], t)
    t = t.replace("ORD", {"hi": "ऑर्डर नंबर", "ta": "ஆர்டர் எண்"}.get(lang, "order number"))
    # Rs amounts: "₹3,820" -> "3820 rupaye"
    cur = {"hi": "रुपये", "en": "rupees", "ta": "ரூபாய்"}.get(lang, "rupees")
    t = re.sub(r"₹\s?([\d,]+(?:\.\d+)?)", lambda m: f"{m.group(1).replace(',', '')} {cur}", t)
    if lang == "hi":
        t = re.sub(r"\d+", lambda m: hi_words(int(m.group())), t)
    elif lang == "en":
        t = re.sub(r"\d+", lambda m: en_words(int(m.group())), t)
    t = t.replace("—", ", ").replace("–", ", ")
    return re.sub(r"\s+", " ", t).strip()


def split_sentences(text: str):
    parts = re.split(r"(?<=[।?!.])\s+", text.strip())
    return [p for p in parts if p.strip()]
