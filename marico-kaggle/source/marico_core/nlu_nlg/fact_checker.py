"""Fact checker for LLM-phrased agent output (design decision D2: facts never come from the LLM).

A candidate sentence is accepted only if every number (digits or number words), every brand and
every product/pack mention also appears in the reference (template-rendered) text, it adds no
discount/scheme promise, and it mentions no other retailer. Otherwise the template is used.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from ..dialogue.policy_firewall import DISCOUNT_PROMISE, other_retailer_mentions
from ..textutil import find_numbers, normalize

BRANDS = ["parachute", "saffola", "livon", "set wet", "setwet", "nihar", "marico"]
COMPETITORS = ["dabur", "bajaj", "emami", "fortune", "patanjali", "dhara", "sundrop", "nivea"]
PROMISE = re.compile(r"(guarantee|गारंटी|free|मुफ़्त|मुफ्त|refund|रिफ़ंड वापस|replacement मिलेगा|deliver(ed)? (by|tomorrow|today)|"
                     r"कल तक|आज ही|tomorrow|कल पहुँच)", re.I)


def numbers_in(text: str, lang: str) -> List[float]:
    vals = [v for _, v, _ in find_numbers(text, lang)]
    vals += [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", text)]
    return sorted(set(round(v, 2) for v in vals))


def brands_in(text: str) -> List[str]:
    t = f" {normalize(text)} "
    return sorted({b.replace("setwet", "set wet") for b in BRANDS + COMPETITORS if f" {b} " in t})


def check(candidate: str, reference: str, lang: str, names: Optional[Dict[str, str]] = None,
          own_id: Optional[str] = None) -> dict:
    v = []
    ref_nums = set(numbers_in(reference, lang)) | set(numbers_in(reference, "en"))
    for n in numbers_in(candidate, lang):
        if n not in ref_nums:
            v.append(f"number_not_in_facts:{n:g}")
    ref_b = set(brands_in(reference))
    for b in brands_in(candidate):
        if b not in ref_b:
            v.append(f"brand_not_in_facts:{b}")
    for pk in re.findall(r"\d+(?:\.\d+)?\s*(?:ml|g|kg|litre|liter|l)\b", candidate.lower()):
        if normalize(pk) not in normalize(reference):
            v.append(f"pack_not_in_facts:{pk}")
    if DISCOUNT_PROMISE.search(candidate) and not DISCOUNT_PROMISE.search(reference):
        v.append("discount_promise")
    if PROMISE.search(candidate) and not PROMISE.search(reference):
        v.append("unauthorised_commitment")
    if names and other_retailer_mentions(candidate, names, own_id):
        v.append("other_retailer_leak")
    if not candidate.strip():
        v.append("empty")
    return {"ok": not v, "violations": v}


def seeded_hallucinations(reference: str) -> List[str]:
    """Corrupted variants of a correct sentence - the checker must block 100% of them."""
    out = []
    nums = re.findall(r"\d+", reference)
    if nums:
        out.append(reference.replace(nums[0], str(int(nums[0]) + 3), 1))
        out.append(reference.replace(nums[-1], str(int(nums[-1]) * 2), 1))
    out.append(reference + " आपको 10% डिस्काउंट भी दे दूँगी।")
    out.append(reference + " I can give you 5 percent discount.")
    out.append(reference + " Saffola Gold 5 litre भी स्टॉक में है।" if "Saffola" not in reference else reference + " Livon Serum 100 ml भी है।")
    out.append(reference + " ₹999 extra.")
    out.append(reference + " Sharma Traders ने भी यही लिया है।")
    out.append(reference + " Delivery kal tak guarantee.")
    return out
