"""Text normalisation and number-word utilities shared by catalogue search and parsers."""
from __future__ import annotations

import functools
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

from .config import load_yaml

# Indic scripts -> ISO language guess (Devanagari is ambiguous hi/mr; resolved by caller)
SCRIPT_RANGES = [
    ("deva", 0x0900, 0x097F), ("beng", 0x0980, 0x09FF), ("guru", 0x0A00, 0x0A7F),
    ("gujr", 0x0A80, 0x0AFF), ("orya", 0x0B00, 0x0B7F), ("taml", 0x0B80, 0x0BFF),
    ("telu", 0x0C00, 0x0C7F), ("knda", 0x0C80, 0x0CFF), ("mlym", 0x0D00, 0x0D7F),
]

_PUNCT_RE = re.compile(r"[।॥,;:!?\"()\[\]{}<>|/\\]+")
_SPACE_RE = re.compile(r"\s+")


def script_of(ch: str) -> str:
    cp = ord(ch)
    for name, lo, hi in SCRIPT_RANGES:
        if lo <= cp <= hi:
            return name
    if ch.isascii() and ch.isalpha():
        return "latn"
    return "other"


def script_profile(text: str) -> Dict[str, int]:
    prof: Dict[str, int] = {}
    for ch in text:
        if ch.isalpha() or unicodedata.category(ch).startswith("M"):
            s = script_of(ch)
            prof[s] = prof.get(s, 0) + 1
    return prof


def dominant_script(text: str) -> Optional[str]:
    prof = {k: v for k, v in script_profile(text).items() if k != "other"}
    if not prof:
        return None
    return max(prof.items(), key=lambda kv: kv[1])[0]


def unicode_digits_to_ascii(text: str) -> str:
    """Convert any Unicode decimal digit (Devanagari, Tamil, Bengali, ...) to ASCII."""
    out = []
    for ch in text:
        if ch.isdigit() and not ch.isascii():
            try:
                out.append(str(unicodedata.digit(ch)))
                continue
            except (TypeError, ValueError):
                pass
        out.append(ch)
    return "".join(out)


def normalize(text: str) -> str:
    """Lower-case, NFC, ASCII digits, punctuation -> space, separate digits from letters."""
    t = unicodedata.normalize("NFC", text or "")
    t = unicode_digits_to_ascii(t).lower()
    t = t.replace("\u200d", "").replace("\u200c", "").replace("'", "").replace("\u2019", "")
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)            # 1,000 -> 1000
    t = _PUNCT_RE.sub(" ", t)
    t = re.sub(r"(?<=\d)(?=[^\d\s.\-])", " ", t)         # 500ml -> 500 ml
    t = re.sub(r"(?<=[^\d\s.\-])(?=\d)", " ", t)         # x15 -> x 15
    t = t.replace(".", " . ").replace("-", " - ")
    t = re.sub(r"(?<=\d) \. (?=\d)", ".", t)              # keep decimals 1.5
    return _SPACE_RE.sub(" ", t).strip()


def tokens(text: str) -> List[str]:
    return [w for w in normalize(text).split(" ") if w and w not in {".", "-"}]


@functools.lru_cache(maxsize=1)
def number_lexicon() -> dict:
    return load_yaml("data/lexicons/number_words.yaml")


@functools.lru_cache(maxsize=None)
def number_words(lang: str) -> Dict[str, float]:
    lex = number_lexicon()
    words: Dict[str, float] = {}
    for code in {lang, "en"}:
        entry = lex.get(code) or {}
        for k, v in (entry.get("words") or {}).items():
            words[unicodedata.normalize("NFC", str(k)).lower()] = float(v)
    return words


@functools.lru_cache(maxsize=None)
def multiplier_words(lang: str) -> Dict[str, float]:
    lex = number_lexicon()
    out: Dict[str, float] = {}
    for code in {lang, "en"}:
        for k, v in ((lex.get(code) or {}).get("multipliers") or {}).items():
            out[unicodedata.normalize("NFC", str(k)).lower()] = float(v)
    return out


def word_to_number(tok: str, lang: str) -> Optional[float]:
    tok = tok.strip().lower()
    if re.fullmatch(r"\d+(\.\d+)?", tok):
        return float(tok)
    return number_words(lang).get(tok)


def find_numbers(text: str, lang: str) -> List[Tuple[int, float, str]]:
    """Return [(token_index, value, surface)] for numbers written as digits or words.

    Handles English compounds ("twenty five"), "N hundred", and Hindi "sau"/"hazaar".
    Token indices refer to tokens(text).
    """
    toks = tokens(text)
    nums = number_words(lang)
    mults = multiplier_words(lang)
    out: List[Tuple[int, float, str]] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        v = None
        if re.fullmatch(r"\d+(\.\d+)?", t):
            v = float(t)
        elif t in nums:
            v = nums[t]
        if v is None:
            i += 1
            continue
        start, surface = i, [t]
        j = i + 1
        # english tens + units: "twenty five"
        if j < len(toks) and v >= 20 and v % 10 == 0 and v < 100 and toks[j] in nums and nums[toks[j]] < 10:
            v += nums[toks[j]]
            surface.append(toks[j])
            j += 1
        # multipliers: "do sau", "two hundred", "ek hazaar"
        if j < len(toks) and toks[j] in mults:
            v *= mults[toks[j]]
            surface.append(toks[j])
            j += 1
            if j < len(toks) and (toks[j] in nums or re.fullmatch(r"\d+", toks[j])):
                add = nums.get(toks[j]) if toks[j] in nums else float(toks[j])
                if add is not None and add < 100:
                    v += add
                    surface.append(toks[j])
                    j += 1
        out.append((start, v, " ".join(surface)))
        i = j
    return out


def fuzzy_ratio(a: str, b: str) -> float:
    import difflib
    return difflib.SequenceMatcher(None, a, b).ratio()


def indian_grouping(n: float) -> str:
    """1234567 -> '12,34,567' (Indian digit grouping)."""
    neg = n < 0
    n = abs(n)
    whole = int(round(n))
    s = str(whole)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts + [tail])
    return ("-" if neg else "") + s
