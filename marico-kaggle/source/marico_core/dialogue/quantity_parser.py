"""Rule-based item / quantity parser (authoritative for quantities - §9.5 arbitration).

Splits an utterance into item segments, finds SKU mentions via CatalogSearch, and pairs them with
quantities written as digits (any script) or number words. Pack sizes ("500 ml"), clock times
("5 baje"), durations and money are never read as quantities. Vague quantities are flagged.
"""
from __future__ import annotations

import re
from typing import Iterable, List, Optional

from ..textutil import find_numbers, normalize, tokens
from .units import unit_of

SEPARATORS = {"aur", "and", "plus", "और", "tatha", "also", "then", "phir", "मற்றும்", "மற்றும்"}
NOT_QTY_AFTER = {"baje", "bje", "बजे", "pm", "am", "ghante", "ghanta", "घंटे", "hour", "hours", "hrs", "minute", "minutes",
                 "min", "mins", "मिनट", "second", "seconds", "din", "days", "day", "दिन", "hafte", "week", "weeks", "mahine",
                 "month", "months", "%", "percent", "pratishat", "rupaye", "rupees", "rs", "₹", "रुपये", "tareekh", "date",
                 "baar", "बार", "saal", "year", "years", "number", "नंबर", "baat", "बात", "sawal", "suggestion",
                 "मணி", "மணிக்கு"}
NOT_QTY_BEFORE = {"rs", "₹", "inr", "rupees", "rupaye", "test", "id", "number", "no", "नंबर"}
VERB_BEFORE_DO = {"de", "kar", "bhej", "le", "rakh", "likh", "dikha", "bata", "ho", "chala", "nikal", "hata", "add",
                  "confirm", "place", "laga", "bol", "kardo", "dedo", "भेज", "कर", "दे", "ले", "रख", "हटा", "लिख"}
VAGUE = [r"thoda (zyada|jyada|kam|aur)", r"(kuch|thode) (zyada|jyada|aur|kam)", r"few more", r"a little more", r"some more",
         r"(pichhli|pichli|last) (baar|bar|time) se (zyada|jyada|kam)", r"more than last time", r"less than last time",
         r"aap (dekh|samajh) lo", r"jitna (sahi|theek|thik) lage", r"you decide", r"whatever you think",
         r"zyada bhej", r"jyada bhej", r"थोड़ा (ज़्यादा|ज्यादा|कम)", r"कुछ (ज़्यादा|ज्यादा)", r"पिछली बार से (ज़्यादा|ज्यादा)",
         r"(kuch|some|thoda|थोड़ा|कुछ)$", r"jitna chahiye", r"enough"]
SAME_AS_LAST = [r"(pichhli|pichli|last) (baar|bar|time) (jitna|jitne|wala|jaisa|jaise)", r"same as last( time)?",
                r"same quantity", r"utna hi", r"utne hi", r"wahi quantity", r"pehle jaisa", r"jitna pichhli baar",
                r"पिछली बार (जितना|जितने|जैसा)", r"उतना ही", r"उतने ही", r"same$"]
REMOVE = [r"hata (do|dijiye|dena|dijie)", r"\bhatao\b", r"\bremove\b", r"nikal (do|dijiye)", r"\bcancel\b",
          r"nahi chahiye", r"mat bhej", r"nahi bhejna", r"don'?t send", r"\bdrop\b", r"हटा (दो|दीजिए)", r"हटाओ",
          r"मत भेज", r"नहीं चाहिए", r"वेண்டாம்", r"வேண்டாம்"]
INCREMENT = [r"(\d+|\w+) (more|extra|zyada|jyada|aur zyada|adhik)", r"(extra|aur) (\d+)\b(?! (ml|g|gm|kg|litre))"]
CORRECTION = [r"(\d+) (nahi|nahin|not|no) (\d+)", r"(\d+) ki jagah (\d+)", r"(\d+) ke bajaye (\d+)",
              r"instead of (\d+),? ?(\d+)", r"not (\d+),? ?(\d+)"]


def _any(patterns, text) -> bool:
    return any(re.search(p, text) for p in patterns)


def _segments(toks: List[str]) -> List[List[int]]:
    segs, cur = [], []
    for i, t in enumerate(toks):
        if t in SEPARATORS:
            if cur:
                segs.append(cur)
            cur = []
        else:
            cur.append(i)
    if cur:
        segs.append(cur)
    return segs


def quantity_candidates(text: str, lang: str, pack_token_idx: Iterable[int] = ()) -> List[dict]:
    """Numbers in `text` that could be quantities (with token index, unit info)."""
    toks = tokens(text)
    pack_idx = set(pack_token_idx)
    out = []
    for idx, val, surface in find_numbers(text, lang):
        n = len(surface.split())
        span = set(range(idx, idx + n))
        if span & pack_idx:
            continue
        nxt = toks[idx + n] if idx + n < len(toks) else ""
        prv = toks[idx - 1] if idx > 0 else ""
        if nxt in NOT_QTY_AFTER or prv in NOT_QTY_BEFORE:
            continue
        if nxt == ":" or re.fullmatch(r":\d+", nxt or ""):
            continue
        if surface in ("do", "दो") and (prv in VERB_BEFORE_DO or (not nxt and prv)):
            continue
        is_digit = bool(re.fullmatch(r"\d+(\.\d+)?", surface))
        unit = unit_of(nxt) if nxt else None
        unit_word = nxt if unit else None
        if not unit and prv and unit_of(prv) in ("box", "dozen"):
            unit, unit_word = unit_of(prv), prv
        if val != int(val) and unit != "dozen":
            continue                                    # fractions only with dozen ("dedh darjan")
        out.append({"idx": idx, "n_tok": n, "value": val, "surface": surface, "digit": is_digit, "unit": unit,
                    "unit_word": unit_word})
    return out


def extract_items(text: str, lang: str, catalog, focus: Optional[List[str]] = None, expecting_number: bool = False,
                  existing_skus: Iterable[str] = ()) -> dict:
    """-> {'items': [...], 'bare_numbers': [...], 'vague': bool, 'same_as_last': bool, 'remove': bool}"""
    norm = normalize(text)
    toks = tokens(text)
    focus = list(focus or [])
    vague = _any(VAGUE, norm)
    same = _any(SAME_AS_LAST, norm)
    remove = _any(REMOVE, norm)
    increment = _any(INCREMENT, norm)
    corr = None
    for p in CORRECTION:
        m = re.search(p, norm)
        if m:
            corr = int(float(m.groups()[-1]))
    items, bare, bare_q = [], [], []
    segs = _segments(toks) or [[]]
    carry_brand_focus = list(focus)
    for seg in segs:
        seg_text = " ".join(toks[i] for i in seg)
        mention = catalog.mentions(seg_text, lang)
        q = quantity_candidates(seg_text, lang, mention["pack_token_idx"])
        seg_toks = seg_text.split()
        # word-numbers count only near a unit / SKU mention, or when the answer is basically just a number
        sku_tok = set(mention["pack_token_idx"])
        for i, t in enumerate(seg_toks):
            if t in catalog.brand_map or t in catalog.concept_map:
                sku_tok.add(i)
        short = len(seg_toks) <= 4
        q = [c for c in q if c["digit"] or c["unit"] or short or expecting_number
             or any(abs(c["idx"] - j) <= 3 for j in sku_tok)]
        res = catalog.search(seg_text, lang=lang, focus=carry_brand_focus, mention=mention)
        litres = None
        if res.get("pack_unmatched"):
            lp = [p for p in res["pack_unmatched"] if p["unit"] == "litre"]
            if lp:
                litres = lp[0]["value"]
        qty, unit, unit_word, qtext, conflict = None, None, None, None, False
        if litres is not None and not q:
            qty, unit, qtext = int(litres), "litre", f"{litres:g} litre"
        elif q:
            if corr is not None and any(int(c["value"]) == corr for c in q):
                pick = [c for c in q if int(c["value"]) == corr][-1]
            elif len(q) == 1:
                pick = q[0]
            else:
                with_unit = [c for c in q if c["unit"]]
                pick = with_unit[0] if len(with_unit) == 1 else None
                conflict = pick is None
            if pick:
                unit, unit_word, qtext = pick["unit"], pick["unit_word"], pick["surface"]
                if unit == "dozen":
                    qty = pick["value"]                 # converted (x12) by the dialogue manager per SKU rules
                else:
                    qty = int(pick["value"])
                if unit == "litre":
                    litres = pick["value"]
        has_sku = res["status"] in ("unique", "ambiguous", "unlisted") or (res["status"] == "none" and mention["any"])
        if has_sku:
            if res["status"] == "unique":
                carry_brand_focus = [c["sku_id"] for c in res["candidates"]] + focus
            items.append({
                "action": "remove" if (remove and qty is None) else ("set" if not increment else "add"),
                "sku_query": seg_text or None,
                "sku_candidates": [c["sku_id"] for c in res["candidates"]],
                "search_status": res["status"], "resolved_by": res.get("resolved_by"),
                "unlisted": res.get("query") if res["status"] == "unlisted" else None,
                "sku_id": res["candidates"][0]["sku_id"] if res["status"] == "unique" else None,
                "quantity": qty if not conflict else None, "quantity_text": qtext, "unit": unit,
                "unit_word": unit_word, "litres": litres, "vague": vague and qty is None,
                "same_as_last": same and qty is None, "increment": increment, "qty_conflict": conflict,
                "source": "rule"})
        else:
            bare.extend(int(c["value"]) if c["unit"] != "dozen" else c["value"] for c in q)
            bare_q.extend({"value": c["value"], "unit": c["unit"]} for c in q)
            if (vague or same or q) and not has_sku:
                items.append({
                    "action": "set" if not increment else "add", "sku_query": None, "sku_candidates": [],
                    "search_status": "no_mention", "resolved_by": None, "unlisted": None, "sku_id": None,
                    "quantity": (int(q[0]["value"]) if len(q) == 1 and q[0]["unit"] != "dozen" else
                                 (q[0]["value"] if len(q) == 1 else None)),
                    "quantity_text": q[0]["surface"] if len(q) == 1 else None,
                    "unit": q[0]["unit"] if len(q) == 1 else None, "unit_word": q[0]["unit_word"] if len(q) == 1 else None,
                    "litres": q[0]["value"] if (len(q) == 1 and q[0]["unit"] == "litre") else None,
                    "vague": vague and not q, "same_as_last": same and not q, "increment": increment,
                    "qty_conflict": len(q) > 1, "source": "rule"})
    # a lone remove command like "gold hata do" keeps action remove; numbers elsewhere are bare answers
    return {"items": items, "bare_numbers": bare, "bare_quantities": bare_q, "vague": vague, "same_as_last": same, "remove": remove,
            "correction_to": corr}
