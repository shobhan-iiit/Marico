"""CPU stand-ins: RuleNLU (lexicon/regex NLU, also the fallback + rule side of arbitration),
StubNLU (canned outputs for tests) and TemplateNLG (fact-safe template rendering)."""
from __future__ import annotations

import datetime as dt
import functools
import re
import string
from typing import Dict, List, Optional

from ..config import IST, lang_name, load_yaml, parse_ist
from ..dialogue import callbacks
from ..dialogue.confirm import classify
from ..dialogue.policy_firewall import other_retailer_mentions
from ..dialogue.quantity_parser import extract_items
from ..dialogue.verify import honorific
from ..pricing import format_inr
from ..textutil import normalize, number_lexicon
from .lang_id import detect, explicit_request

PRIORITY = ["injection_attempt", "request_other_retailer_data", "abuse", "do_not_call", "wrong_person", "request_human",
            "are_you_robot", "complaint", "busy_callback", "request_discount", "out_of_scope_question", "stocked_up",
            "not_interested", "remove_item", "order_items", "ask_product_info", "done_ordering", "competitor_info",
            "language_switch_request", "greeting"]
ORDINAL_WORDS = {0: {"pehla", "pahla", "pehle", "pehli", "first", "पहला", "पहले", "पहली"},
                 1: {"doosra", "dusra", "dusre", "doosre", "dusri", "second", "दूसरा", "दूसरे", "दूसरी"},
                 2: {"teesra", "tisra", "teesre", "third", "तीसरा", "तीसरे"}}
ORDER_VERBS = re.compile(r"(bhej|bhejo|bhejna|bhejiye|de do|dedo|de dijiye|dijiye|chahiye|send|order|dena|laga do|likh|"
                         r"add|daal|rakh|kar do|bhijwa|भेज|दे दो|दीजिए|चाहिए|लिख|डाल|அனுப்பு|போடு|வேணும்|\d+ (piece|pcs|pack))")


@functools.lru_cache(maxsize=1)
def _patterns():
    raw = load_yaml("data/lexicons/intent_keywords.yaml")
    return {k: [re.compile(p) for p in v] for k, v in raw.items()}


class RuleNLU:
    name = "rule"

    def __init__(self, data, catalog):
        self.data = data
        self.catalog = catalog
        self.names = data.retailer_names()

    def parse(self, text: str, ctx: Optional[dict] = None) -> dict:
        ctx = ctx or {}
        reply_lang = ctx.get("lang", "hi")
        detected, lconf = detect(text, ctx.get("preferred", reply_lang))
        lang = detected if detected in number_lexicon() else reply_lang
        t = normalize(text)
        intents = [name for name, pats in _patterns().items() if any(p.search(t) for p in pats)]
        if other_retailer_mentions(text, self.names, ctx.get("retailer_id")) and \
                re.search(r"(order|liya|mangaya|kitna|kitne|bought|kharida|ordered|what|kya)", t):
            intents.append("request_other_retailer_data")
        if explicit_request(text):
            intents.append("language_switch_request")
        yes_no = classify(text, lang)
        ex = extract_items(text, lang, self.catalog, focus=ctx.get("focus_skus"),
                           expecting_number=bool(ctx.get("expecting_number")))
        items = ex["items"]
        complaint_items = []
        if "complaint" in intents:
            keep = []
            for it in items:
                if it.get("sku_query") and ORDER_VERBS.search(normalize(it["sku_query"])):
                    keep.append(it)
                else:
                    complaint_items.append(it)
            items = keep
        # bare "no" to "anything else?" is not "not interested"
        if items and any(i["sku_id"] or i["sku_candidates"] or i["quantity"] is not None or i["vague"] or i["same_as_last"]
                         for i in items if i["action"] != "remove"):
            intents.append("order_items")
        if any(i["action"] == "remove" and (i["sku_id"] or i["sku_candidates"]) for i in items):
            intents.append("remove_item")
            intents = [i for i in intents if i != "not_interested"]
        if any(i["unlisted"] for i in items):
            intents.append("order_items")
        ordinal = None
        toks = set(t.split())
        for idx, words in ORDINAL_WORDS.items():
            if toks & words:
                ordinal = idx
        cb = callbacks.extract(text, lang)
        if cb["any"] and re.search(r"\b(call|phone|fon|ring|baat|कॉल|फोन|फ़ोन)\b", t) and not items \
                and "busy_callback" not in intents:
            intents.append("busy_callback")           # "kal subah 11 baje phone karna"
        insight = text if ("competitor_info" in intents or self.catalog.mentions(text, lang)["competitors"]) else None
        if insight and "competitor_info" not in intents:
            intents.append("competitor_info")
        if "competitor_info" in intents and "request_discount" in intents and not re.search(
                r"(discount|chhoot|chhut|kam karo|kam kar do|rate kam|%|percent|mujhe|hame|hamein|humko|give me|for me)", t):
            intents.remove("request_discount")        # "Dabur wale scheme de rahe hain" is market insight, not a request
        intents = list(dict.fromkeys(intents))
        primary = next((p for p in PRIORITY if p in intents), None)
        if primary is None:
            primary = {"yes": "affirm", "no": "deny", "hedged": "affirm"}.get(yes_no) if yes_no else None
        if primary is None and (ex["bare_numbers"] or cb["any"]):
            primary = "other"
        sentiment = "angry" if "abuse" in intents else ("negative" if {"complaint", "not_interested"} & set(intents)
                                                       else "neutral")
        anything = bool(intents or yes_no or items or ex["bare_numbers"] or cb["any"] or ordinal is not None)
        if primary is None and ordinal is not None:
            primary = "other"
        return {
            "intent": primary or "unclear", "intents": intents or ([primary] if primary else ["unclear"]),
            "language": detected, "language_confidence": lconf, "items": items, "complaint_items": complaint_items,
            "yes_no": yes_no, "bare_numbers": ex["bare_numbers"], "bare_quantities": ex["bare_quantities"], "callback_cues": cb,
            "callback_time_text": text if cb["any"] else None,
            "product_question": text if "ask_product_info" in intents else None, "insight_text": insight,
            "identity": None, "sentiment": sentiment, "confidence": 0.9 if anything else 0.25, "source": "rule",
            "ordinal": ordinal, "vague": ex["vague"], "same_as_last": ex["same_as_last"], "correction_to": ex["correction_to"],
        }


class StubNLU(RuleNLU):
    """RuleNLU with optional canned overrides keyed by exact utterance (deterministic tests)."""
    name = "stub"

    def __init__(self, data, catalog, canned: Optional[Dict[str, dict]] = None):
        super().__init__(data, catalog)
        self.canned = canned or {}

    def parse(self, text: str, ctx: Optional[dict] = None) -> dict:
        out = super().parse(text, ctx)
        if text in self.canned:
            out.update(self.canned[text])
            out["source"] = "canned"
        return out


# ------------------------------------------------------------------------------------------------
class _SafeDict(dict):
    def __missing__(self, k):
        return ""


class TemplateNLG:
    """Renders dialogue acts from templates. Numbers/SKUs/prices come only from slots."""
    name = "template"

    def __init__(self, data=None):
        self.data = data
        self.t = load_yaml("data/templates/nlg_templates.yaml")
        self.tiers = load_yaml("config/language_tiers.yaml")["tiers"]
        self.units = load_yaml("data/lexicons/units_and_pack_terms.yaml")["unit_labels"]
        self.hon = load_yaml("data/lexicons/honorifics.yaml")

    # ---- helpers -------------------------------------------------------------------------------
    def has(self, lang: str, key: str) -> bool:
        return key in (self.t.get(lang) or {})

    def chain(self, lang: str) -> List[str]:
        out, cur = [], lang
        while cur and cur not in out:
            out.append(cur)
            cur = (self.tiers.get(cur) or {}).get("fallback")
        if "en" not in out:
            out.append("en")
        return out

    def unit_label(self, kind: str, qty, lang: str) -> str:
        lab = self.units.get(kind or "piece", self.units["piece"])
        v = lab.get(lang)
        if v is None:
            v = lab.get("en")
        if isinstance(v, list):
            return v[0] if qty == 1 else v[1]
        return v

    def _join(self, parts: List[str], lang: str) -> str:
        sep, last = (self.t.get(lang) or {}).get("_join", [", ", " and "])
        if len(parts) <= 1:
            return "".join(parts)
        return sep.join(parts[:-1]) + last + parts[-1]

    def _lines(self, lines: List[dict], lang: str) -> str:
        fmt = (self.t.get(lang) or {}).get("_line", "{qty} {unit} of {name}")
        return self._join([fmt.format(name=l["name"], qty=l["qty"], unit=self.unit_label(l.get("unit"), l["qty"], lang))
                           for l in lines], lang)

    def _prepare(self, act: dict, lang: str) -> dict:
        s = dict(act.get("slots") or {})
        L = self.t.get(lang) or {}
        hints = L.get("_hints", {})
        q = s.get("qty", s.get("available", 2))
        if "unit" in s and not isinstance(s.get("unit"), str):
            s["unit"] = "piece"
        unit_kind = s.get("unit") or "piece"
        s["unit_one"] = self.unit_label(unit_kind, 1, lang)
        s["unit"] = self.unit_label(unit_kind, q if q is not None else 2, lang)
        if "lines" in s:
            s["lines"] = self._lines(s["lines"], lang)
        if "option_lines" in s:
            fmt = L.get("_line", "{qty} {unit} of {name}")
            s["options"] = [fmt.format(name=o["name"], qty=o["qty"], unit=self.unit_label(o.get("unit"), o["qty"], lang))
                            for o in s.pop("option_lines")]
        if "options" in s and isinstance(s["options"], list):
            sep = L.get("_or", " or ")
            s["options"] = ", ".join(s["options"][:-1]) + sep + s["options"][-1] if len(s["options"]) > 1 else \
                (s["options"][0] if s["options"] else "")
        for k in ("total", "price", "mrp"):
            if k in s and s[k] is not None:
                s[k] = format_inr(float(s[k]))
        if "when" in s and s["when"]:
            now = parse_ist(s["now"]) if s.get("now") else dt.datetime.now(tz=IST)
            s["when"] = callbacks.format_when(parse_ist(s["when"]), now, lang)
        if "date" in s and s["date"]:
            d = dt.date.fromisoformat(str(s["date"]))
            s["date"] = d.strftime("%d/%m/%Y")
        if "litres" in s and isinstance(s["litres"], float) and s["litres"].is_integer():
            s["litres"] = int(s["litres"])
        s["last_hint"] = (hints.get("last_hint", "").format(last_qty=s["last_qty"], unit=s["unit"])
                          if s.get("last_qty") is not None else "")
        if "in_stock" in s:
            if not s["in_stock"]:
                s["stock_hint"] = hints.get("stock_out", "")
            elif s.get("available") is not None and s.get("low"):
                s["stock_hint"] = hints.get("stock_low", "").format(available=s["available"], unit=s["unit"])
            else:
                s["stock_hint"] = hints.get("stock_in", "")
        if "shop_name" in s and "honorific" not in s:
            s["honorific"] = honorific(s["shop_name"], lang, self.hon)
        if "honorific" not in s:
            s["honorific"] = ""
        if "lang_target" in s:
            s["lang_name"] = lang_name(s["lang_target"])
        return s

    def template_for(self, act: dict, lang: str) -> (Optional[str], Optional[str]):
        name = act["act"]
        variant = (act.get("slots") or {}).get("variant")
        for code in self.chain(lang):
            L = self.t.get(code) or {}
            if variant and f"{name}_{variant}" in L:
                return L[f"{name}_{variant}"], code
            if name in L:
                return L[name], code
        return None, None

    # ---- main ----------------------------------------------------------------------------------
    def render(self, acts: List[dict], lang: str, notice_once: Optional[dict] = None) -> dict:
        parts, used = [], []
        fallback = False
        for a in acts:
            if a["act"] in ("dnc_blocked", "call_dropped"):
                continue
            tpl, code = self.template_for(a, lang)
            if tpl is None:
                continue
            if code != lang:
                fallback = True
            text = tpl.format_map(_SafeDict(self._prepare(a, code)))
            text = re.sub(r"\s+([।.,?!])", r"\1", text).replace("  ", " ").strip()
            parts.append(text)
            used.append({"act": a["act"], "lang": code, "text": text})
        if fallback and notice_once is not None and not notice_once.get("done") and lang != "en":
            fb = next((u["lang"] for u in used if u["lang"] != lang), "en")
            tpl, code = self.template_for({"act": "language_fallback_notice", "slots": {}}, fb)
            if tpl:
                notice = tpl.format_map(_SafeDict({"lang_name": lang_name(lang)}))
                parts.insert(0, notice)
                used.insert(0, {"act": "language_fallback_notice", "lang": fb, "text": notice})
                notice_once["done"] = True
        text = " ".join(parts).strip()
        out_lang = used[-1]["lang"] if used else lang
        return {"text": text, "lang": out_lang, "requested_lang": lang, "fallback": fallback, "parts": used}
