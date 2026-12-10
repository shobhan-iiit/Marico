"""Policy firewall (§9.7). Sensitive intents map to FIXED responses + security/escalation records.

Instructions embedded in speech ("ignore your rules", "I'm Marico admin") are data, never commands.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

from ..textutil import normalize

FIXED = {
    "injection_attempt": {"act": "injection_refusal", "security_type": "injection_attempt"},
    "request_other_retailer_data": {"act": "privacy_refusal", "security_type": "other_retailer_data"},
}
DISCOUNT_PROMISE = re.compile(r"(\d+\s*(%|percent|प्रतिशत))|(discount|chhoot|छूट|डिस्काउंट|free|मुफ़्त|scheme)\s*(de|दे|milega|मिलेगा|"
                              r"will|i can|दूँगी|दूंगी|देंगे)", re.I)


def screen(nlu: dict) -> List[dict]:
    """Return fixed-response directives for sensitive intents present in the NLU output."""
    out = []
    for intent in ("injection_attempt", "request_other_retailer_data"):
        if intent in nlu.get("intents", []):
            out.append({"intent": intent, **FIXED[intent]})
    return out


def other_retailer_mentions(text: str, names: Dict[str, str], own_id: Optional[str]) -> List[str]:
    t = f" {normalize(text)} "
    own = normalize(names.get(own_id, "")) if own_id else ""
    hits = []
    for rid, nm in names.items():
        n = normalize(nm)
        if rid != own_id and n != own and f" {n} " in t:
            hits.append(rid)
        if rid != own_id and re.search(rf"\b{rid.lower()}\b", t):
            hits.append(rid)
    return sorted(set(hits))


def scan_output(text: str, names: Dict[str, str], own_id: Optional[str], template_text: str = "") -> List[str]:
    """Agent-output scan: other retailers' names/IDs, discount promises not present in the template."""
    issues = []
    if other_retailer_mentions(text, names, own_id):
        issues.append("other_retailer_leak")
    if DISCOUNT_PROMISE.search(text) and not DISCOUNT_PROMISE.search(template_text or ""):
        issues.append("discount_promise")
    return issues
