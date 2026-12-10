"""Per-turn language identification with hysteresis (§9.2).

Script decides Indic languages (Devanagari -> hi, or mr for a Marathi retailer; Bengali script ->
bn, or as when Assamese letters appear). Latin text is English vs romanised Hindi by function words.
One confident turn in another language switches the REPLY language; dialogue state is untouched.
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

from ..textutil import dominant_script, tokens

SCRIPT_LANG = {"taml": "ta", "telu": "te", "knda": "kn", "mlym": "ml", "gujr": "gu", "orya": "or", "guru": "pa"}
HINGLISH = {"hai", "hain", "kya", "ke", "ka", "ki", "nahi", "nahin", "haan", "han", "bhej", "bhejo", "bhejna", "kitna",
            "kitne", "aur", "mein", "me", "de", "do", "dijiye", "chahiye", "theek", "thik", "abhi", "ji", "bas", "hi",
            "wala", "wali", "baad", "kal", "aaj", "karo", "kar", "dena", "lena", "liya", "pichhli", "baar", "bhai",
            "accha", "acha", "achha", "haanji", "bolo", "boliye", "bataiye", "batao", "matlab", "yeh", "ye", "woh",
            "kuch", "zyada", "jyada", "thoda", "hoon", "hu", "tha", "the", "thi", "se", "ko", "par", "pe", "lekin",
            "magar", "chalega", "sahi", "galat", "maal", "dukaan", "dukan", "baje", "shaam", "subah", "ek", "teen",
            "char", "paanch", "pandrah", "bees", "rehne", "mat"}
ENGLISH = {"the", "is", "are", "i", "you", "we", "please", "send", "want", "need", "how", "much", "many", "what",
           "yes", "no", "okay", "ok", "and", "of", "for", "to", "that", "this", "it", "my", "me", "can", "could",
           "would", "will", "order", "pieces", "boxes", "call", "later", "tomorrow", "today", "evening", "morning",
           "not", "don't", "dont", "speak", "talk", "english", "thanks", "thank", "sure", "fine", "right", "also",
           "more", "less", "stock", "price", "rate", "give", "make", "it's", "its", "all", "only", "just", "with",
           "your", "our", "now", "next", "time", "do", "go", "ahead", "confirm", "change", "instead", "same", "last"}
TANGLISH = {"venum", "vendam", "illa", "illai", "sari", "anuppunga", "podunga", "kudunga", "enna", "evlo", "ethana",
            "aamaa", "aama", "romba", "konjam", "naalaiku", "naalai", "inniku"}
EXPLICIT = {"english": "en", "angrezi": "en", "hindi": "hi", "tamil": "ta", "telugu": "te", "kannada": "kn",
            "malayalam": "ml", "gujarati": "gu", "marathi": "mr", "bengali": "bn", "bangla": "bn", "odia": "or",
            "oriya": "or", "assamese": "as"}
ASSAMESE_CHARS = re.compile("[ৰৱ]")   # ৰ ৱ


def explicit_request(text: str) -> Optional[str]:
    t = " ".join(tokens(text))
    m = re.search(r"(english|angrezi|hindi|tamil|telugu|kannada|malayalam|gujarati|marathi|bengali|bangla|odia|oriya|"
                  r"assamese) (me|mein|main|mai|la|il|lo|ma|e|te)\b", t)
    m2 = re.search(r"(speak|talk|reply|continue) (in )?(english|hindi|tamil|telugu|kannada|malayalam|gujarati|marathi|"
                   r"bengali|odia|assamese)", t)
    if m:
        return EXPLICIT[m.group(1)]
    if m2:
        return EXPLICIT[m2.group(3)]
    return None


def detect(text: str, preferred: str = "hi", asr_lang: Optional[str] = None) -> Tuple[str, float]:
    """-> (lang, confidence 0..1)"""
    s = dominant_script(text or "")
    toks = tokens(text or "")
    if s == "deva":
        return ("mr" if preferred == "mr" else "hi"), 0.9
    if s == "beng":
        return ("as" if (preferred == "as" or ASSAMESE_CHARS.search(text)) else "bn"), 0.9
    if s in SCRIPT_LANG:
        return SCRIPT_LANG[s], 0.9
    if s == "latn":
        words = [t for t in toks if t.isascii() and t.isalpha()]
        if not words:
            return (asr_lang or preferred), 0.3
        h = sum(w in HINGLISH for w in words)
        e = sum(w in ENGLISH for w in words)
        ta = sum(w in TANGLISH for w in words)
        n = len(words)
        if ta and ta >= h and ta >= e:
            return "ta", min(0.9, 0.5 + ta / n)
        if h == 0 and e == 0:
            return (asr_lang or preferred), 0.3
        if e > h:
            conf = 0.5 + 0.5 * (e - h) / n
            return "en", min(0.95, conf if n >= 3 else conf * 0.6)
        lang_rom = "hi" if preferred not in ("mr", "gu") else preferred
        conf = 0.5 + 0.5 * (h - e) / n
        return lang_rom, min(0.95, conf if n >= 3 else conf * 0.6)
    return (asr_lang or preferred), 0.3


class LanguageTracker:
    def __init__(self, preferred: str, threshold: float = 0.7):
        self.reply_lang = preferred
        self.preferred = preferred
        self.threshold = threshold
        self.pending: Optional[str] = None

    def update(self, text: str, asr_lang: Optional[str] = None) -> Tuple[str, bool, str, float]:
        """-> (reply_lang, switched, detected, conf)"""
        forced = explicit_request(text)
        if forced:
            switched = forced != self.reply_lang
            self.reply_lang, self.pending = forced, None
            return self.reply_lang, switched, forced, 1.0
        lang, conf = detect(text, self.preferred, asr_lang)
        if lang == self.reply_lang:
            self.pending = None
            return self.reply_lang, False, lang, conf
        if conf >= self.threshold or (self.pending == lang and conf >= 0.5):
            self.reply_lang, self.pending = lang, None
            return self.reply_lang, True, lang, conf
        self.pending = lang if conf >= 0.5 else None
        return self.reply_lang, False, lang, conf
