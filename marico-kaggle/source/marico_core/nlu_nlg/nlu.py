"""LLM NLU: schema-constrained JSON from the LLM, merged with the rule parser by explicit arbitration (§9.5)."""
from __future__ import annotations

import json
import time
from typing import Optional

from ..config import cfg_path
from ..contracts import errors as contract_errors
from ..dialogue.arbitration import merge
from ..textutil import normalize, tokens
from .llm_client import extract_json
from .stubs import RuleNLU

LLM_INTENTS = ["affirm", "deny", "busy_callback", "not_interested", "order_items", "remove_item", "done_ordering",
               "ask_product_info", "request_discount", "out_of_scope_question", "request_human", "complaint",
               "wrong_person", "do_not_call", "stocked_up", "competitor_info", "are_you_robot",
               "request_other_retailer_data", "injection_attempt", "abuse", "language_switch_request", "greeting", "other"]


def llm_schema(sku_ids) -> dict:
    """Small, guided-decoding-friendly schema (no nulls; 'none'/0 sentinels)."""
    return {"type": "object", "additionalProperties": False,
            "properties": {
                "intents": {"type": "array", "items": {"type": "string", "enum": LLM_INTENTS}, "maxItems": 4},
                "items": {"type": "array", "maxItems": 5, "items": {"type": "object", "additionalProperties": False,
                          "properties": {"sku_id": {"type": "string", "enum": list(sku_ids) + ["UNKNOWN"]},
                                         "sku_query": {"type": "string", "maxLength": 60},
                                         "quantity": {"type": "integer", "minimum": 0, "maximum": 100000},
                                         "unit": {"type": "string", "enum": ["selling_unit", "box", "dozen", "litre"]},
                                         "action": {"type": "string", "enum": ["set", "add", "remove"]},
                                         "vague": {"type": "boolean"}, "same_as_last": {"type": "boolean"}},
                          "required": ["sku_id", "sku_query", "quantity", "unit", "action", "vague", "same_as_last"]}},
                "yes_no": {"type": "string", "enum": ["yes", "no", "hedged", "none"]},
                "callback_time_text": {"type": "string", "maxLength": 60},
                "insight_text": {"type": "string", "maxLength": 120},
                "sentiment": {"type": "string", "enum": ["positive", "neutral", "negative", "angry"]},
                "language": {"type": "string", "enum": ["hi", "en", "ta", "te", "kn", "ml", "gu", "mr", "bn", "or", "as"]},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
            "required": ["intents", "items", "yes_no", "callback_time_text", "insight_text", "sentiment", "language",
                         "confidence"]}


class LLMNLU:
    name = "llm+rule"

    def __init__(self, data, catalog, client, max_tokens: int = 256):
        self.data = data
        self.catalog = catalog
        self.client = client
        self.rule = RuleNLU(data, catalog)
        self.max_tokens = max_tokens
        self.schema = llm_schema(data.sku_ids())
        sys_t = open(cfg_path("marico_core", "nlu_nlg", "prompts", "nlu_system.txt"), encoding="utf-8").read()
        self.system = sys_t.replace("{schema_hint}", "JSON schema:\n" + json.dumps(self.schema, ensure_ascii=False))
        self.catalogue_lines = "\n".join(f"{s}: {data.sku(s)['short_name']} ({data.sku(s)['category']}, sold per "
                                         f"{data.sku(s)['unit_kind']})" for s in data.sku_ids())
        self.stats = {"calls": 0, "json_valid": 0, "fallbacks": 0, "ms": []}

    def _messages(self, text: str, ctx: dict) -> list:
        focus = ", ".join(f"{s} {self.data.sku(s)['short_name']}" for s in (ctx.get("focus_skus") or [])[:4]) or "none"
        context = (f"CONTEXT\nCatalogue:\n{self.catalogue_lines}\nDialogue phase: {ctx.get('phase')}; "
                   f"agent is waiting for: {ctx.get('pending') or 'anything'}; products just discussed: {focus}; "
                   f"reply language: {ctx.get('lang')}")
        return [{"role": "system", "content": self.system},
                {"role": "user", "content": f"{context}\n\nRETAILER UTTERANCE: {text}"}]

    def _convert(self, raw: dict, text: str, lang: str) -> dict:
        items = []
        toks = set(tokens(text))
        for it in raw.get("items") or []:
            sid = it.get("sku_id")
            sid = None if sid in (None, "UNKNOWN") else sid
            q = it.get("quantity")
            q = None if not q else int(q)
            grounded = False
            if sid:
                res = self.catalog.search(it.get("sku_query") or "", lang=lang)
                q_toks = set(tokens(it.get("sku_query") or ""))
                grounded = (res["status"] == "unique" and res["candidates"][0]["sku_id"] == sid
                            and len(q_toks & toks) >= max(1, len(q_toks) // 2))
            items.append({"action": it.get("action", "set"), "sku_query": it.get("sku_query"), "sku_id": sid,
                          "quantity": q, "unit": None if it.get("unit") in (None, "selling_unit") else it["unit"],
                          "vague": bool(it.get("vague")), "same_as_last": bool(it.get("same_as_last")),
                          "grounded_sku": grounded})
        yn = raw.get("yes_no")
        intents = [i for i in raw.get("intents") or [] if i in LLM_INTENTS]
        return {"intent": intents[0] if intents else "other", "intents": intents, "items": items,
                "yes_no": None if yn in (None, "none") else yn,
                "callback_time_text": raw.get("callback_time_text") or None,
                "insight_text": raw.get("insight_text") or None, "sentiment": raw.get("sentiment", "neutral"),
                "language": raw.get("language", lang), "confidence": float(raw.get("confidence", 0.7))}

    def parse(self, text: str, ctx: Optional[dict] = None) -> dict:
        ctx = ctx or {}
        rule = self.rule.parse(text, ctx)
        if not (text or "").strip():
            return rule
        t0 = time.perf_counter()
        self.stats["calls"] += 1
        try:
            raw_text = self.client.chat(self._messages(text, ctx), max_tokens=self.max_tokens, json_schema=self.schema)
            raw = extract_json(raw_text)
        except Exception as e:
            raw, raw_text = None, f"ERROR {e}"
        ms = (time.perf_counter() - t0) * 1000
        self.stats["ms"].append(ms)
        if not isinstance(raw, dict):
            self.stats["fallbacks"] += 1
            rule["llm"] = {"ok": False, "ms": ms, "raw": raw_text[:300]}
            return rule
        self.stats["json_valid"] += 1
        llm = self._convert(raw, text, rule.get("language") or ctx.get("lang", "hi"))
        out = merge(rule, llm, text, rule.get("language") or "hi")
        if out["intent"] == "unclear" and out.get("intents") and out["intents"] != ["unclear"]:
            out["intent"] = next(i for i in out["intents"] if i != "unclear")
        out["intents"] = [i for i in out["intents"] if i != "unclear"] or ["unclear"]
        out["llm"] = {"ok": True, "ms": ms, "raw": raw, "contract_errors": contract_errors(
            {k: out[k] for k in ("intent", "intents", "items", "language", "confidence")}, "nlu_output")[:3]}
        return out
