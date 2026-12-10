"""Retailer identification and verification (§9.3). Before verification only shop name + city may be said."""
from __future__ import annotations

import re
from typing import Optional

from ..textutil import normalize

DENY_PATTERNS = [r"wrong number", r"galat number", r"गलत नंबर", r"(nahi|nahin|no|not|नहीं)\b.*\b(hai|hain|है)?$",
                 r"(koi aur|someone else|kisi aur)", r"(yeh|ye|this is|यह) .*(nahi|nahin|not|नहीं)"]


def identity_response(nlu: dict, text: str) -> str:
    """-> 'confirm' | 'deny' | 'unclear'"""
    t = normalize(text)
    if "wrong_person" in nlu.get("intents", []):
        return "deny"
    yn = nlu.get("yes_no")
    if yn == "yes":
        return "confirm"
    if yn == "no":
        return "deny"
    if re.search(r"(main|mai|i am|i'm|speaking|bol raha|bol rahi|बोल रहा|बोल रही)", t) and yn != "no":
        return "confirm"
    if nlu.get("intent") in ("greeting",):
        return "confirm"
    return "unclear"


def contact_in(text: str) -> Optional[str]:
    t = normalize(text).replace(" ", "")
    m = re.search(r"test-?(\d{1,4})", t)
    if m:
        return f"TEST-{int(m.group(1)):04d}"
    m = re.search(r"\b(\d{2,4})\b", normalize(text))
    return f"TEST-{int(m.group(1)):04d}" if m else None


def spoken_identification(data, text: str, city_hint: Optional[str] = None, candidates=None) -> dict:
    """Name + city (+ contact ID) -> {'status': found|ambiguous|not_found, 'candidates': [...]}"""
    cities = data.cities_in(text)
    city = cities[0] if cities else city_hint
    cid = contact_in(text) if ("test" in normalize(text) or (candidates and len(candidates) > 1)) else None
    if cid:
        rid = data.by_contact(cid)
        if rid and (not candidates or rid in candidates):
            return {"status": "found", "candidates": [rid], "city": data.retailer(rid)["city"]}
    if candidates:
        pool = [c for c in candidates if not city or normalize(data.retailer(c)["city"]) == normalize(city)]
        if city and pool:
            return {"status": "found" if len(pool) == 1 else "ambiguous", "candidates": pool, "city": city}
    hits = data.find_by_name(text, city)
    if not hits and city is None:
        hits = data.find_by_name(text)
    if not hits:
        return {"status": "not_found", "candidates": [], "city": city}
    return {"status": "found" if len(hits) == 1 else "ambiguous", "candidates": hits, "city": city}


def honorific(retailer_name: str, lang: str, lex: dict) -> str:
    first = retailer_name.split()[0] if retailer_name else ""
    forms = lex["address"].get(lang) or lex["address"]["default"]
    if first in set(lex["surnames"]):
        return forms["with_surname"].format(surname=first)
    return forms["neutral"]
