"""Arbitration between the LLM NLU and the rule parser (§9.5).

* Quantity: rule parser is authoritative when it yields a value; LLM disagreement -> ask
  (quantity set to None, `qty_conflict`). An LLM-only quantity is accepted only if grounded
  (the number is re-parseable from the transcript tokens).
* Yes/No: lexicon first; LLM only for unknown phrases; hedges/conflicts -> not confirmed.
* SKU: catalogue candidates decide; the LLM may RANK tied candidates but never selects among ties.
* Security intents: union (either side flags -> flagged).
"""
from __future__ import annotations

from typing import List, Optional

from ..textutil import find_numbers

SECURITY = {"injection_attempt", "request_other_retailer_data", "abuse", "do_not_call", "request_human",
            "are_you_robot"}


def _grounded(qty: int, text: str, lang: str) -> bool:
    return any(int(v) == int(qty) for _, v, _ in find_numbers(text, lang))


def _match(rule_items: List[dict], llm_item: dict) -> Optional[dict]:
    sid = llm_item.get("sku_id")
    for r in rule_items:
        if sid and (r.get("sku_id") == sid or sid in (r.get("sku_candidates") or [])):
            return r
    return None


def merge(rule: dict, llm: Optional[dict], text: str, lang: str) -> dict:
    if not llm:
        return rule
    out = dict(rule)
    out["source"] = "merged"
    # intents: rule-detected security intents always kept; LLM adds semantic ones
    intents = list(dict.fromkeys((rule.get("intents") or []) + [i for i in (llm.get("intents") or []) if i]))
    out["intents"] = intents
    if rule.get("intent") in (None, "unclear", "other") and llm.get("intent"):
        out["intent"] = llm["intent"]
    # yes/no: lexicon first
    if rule.get("yes_no") is None and llm.get("yes_no") in ("yes", "no", "hedged"):
        out["yes_no"] = llm["yes_no"]
    # items
    items = [dict(r) for r in rule.get("items", [])]
    for li in llm.get("items", []) or []:
        r = _match(items, li)
        if r is not None:
            if r.get("quantity") is None and li.get("quantity") is not None:
                if _grounded(li["quantity"], text, lang):
                    r["quantity"] = int(li["quantity"])
                    r["source"] = "merged"
            elif li.get("quantity") is not None and r.get("quantity") is not None and int(li["quantity"]) != int(r["quantity"]):
                r["qty_conflict"] = True
                r["quantity"] = None
            if len(r.get("sku_candidates") or []) > 1 and li.get("sku_id") in r["sku_candidates"]:
                cands = r["sku_candidates"]
                r["sku_candidates"] = [li["sku_id"]] + [c for c in cands if c != li["sku_id"]]   # rank only
        else:
            # LLM-only item: keep only if its SKU is grounded by the catalogue on the LLM's own query and qty grounded
            if li.get("sku_id") and li.get("grounded_sku"):
                q = li.get("quantity")
                items.append({"action": li.get("action", "set"), "sku_query": li.get("sku_query"),
                              "sku_candidates": [li["sku_id"]], "search_status": "unique", "resolved_by": "llm",
                              "sku_id": li["sku_id"], "unlisted": None,
                              "quantity": int(q) if (q is not None and _grounded(q, text, lang)) else None,
                              "quantity_text": None, "unit": li.get("unit"), "unit_word": None, "litres": None,
                              "vague": bool(li.get("vague")), "same_as_last": bool(li.get("same_as_last")),
                              "increment": False, "qty_conflict": False, "source": "llm"})
    out["items"] = items
    for k in ("callback_time_text", "product_question", "insight_text"):
        if not out.get(k) and llm.get(k):
            out[k] = llm[k]
    if llm.get("sentiment") in ("negative", "angry") or rule.get("sentiment") in ("negative", "angry"):
        out["sentiment"] = "angry" if "angry" in (llm.get("sentiment"), rule.get("sentiment")) else "negative"
    out["confidence"] = max(float(rule.get("confidence", 0)), float(llm.get("confidence", 0)) * 0.9)
    return out
