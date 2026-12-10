"""LLM-assisted NLG: templates first; optional LLM paraphrase / translation, always fact-checked.

* A language with a template -> template text (paraphrase only if enabled and it passes the fact checker).
* A language without a template (Tier-2/3) -> English rendering translated by the LLM, fact-checked;
  on failure -> the tier's fallback language with a one-time notice (TemplateNLG behaviour).
"""
from __future__ import annotations

import re
import time
from typing import List, Optional

from ..config import cfg_path, lang_name
from . import fact_checker
from .stubs import TemplateNLG


class LLMNLG(TemplateNLG):
    name = "template+llm"

    def __init__(self, data=None, client=None, paraphrase: bool = False, translate: bool = True, max_tokens: int = 160):
        super().__init__(data)
        self.client = client
        self.paraphrase = paraphrase
        self.translate = translate
        self.max_tokens = max_tokens
        rd = lambda f: open(cfg_path("marico_core", "nlu_nlg", "prompts", f), encoding="utf-8").read()  # noqa: E731
        self.p_para, self.p_tr = rd("nlg_paraphrase.txt"), rd("translate.txt")
        self.names = data.retailer_names() if data is not None else {}
        self.stats = {"paraphrase_ok": 0, "paraphrase_blocked": 0, "translate_ok": 0, "translate_blocked": 0, "ms": []}

    def _llm(self, prompt: str) -> str:
        t0 = time.perf_counter()
        out = self.client.chat([{"role": "user", "content": prompt}], max_tokens=self.max_tokens)
        self.stats["ms"].append((time.perf_counter() - t0) * 1000)
        return re.sub(r"^[\"'“”]+|[\"'“”]+$", "", (out or "").strip().split("\n")[0].strip())

    def render(self, acts: List[dict], lang: str, notice_once: Optional[dict] = None, own_id: Optional[str] = None) -> dict:
        base = super().render(acts, lang, notice_once=None if (self.client and self.translate) else notice_once)
        if self.client is None:
            return base
        parts = []
        for p in base["parts"]:
            text, used = p["text"], p["lang"]
            if used != lang and self.translate and lang != "en":
                en = super().render([a for a in acts if a["act"] == p["act"]][:1], "en")["text"] or text
                try:
                    cand = self._llm(self.p_tr.format(lang_name=lang_name(lang), text=en))
                    chk = fact_checker.check(cand, en, lang, self.names, own_id)
                    if chk["ok"]:
                        text, used = cand, lang
                        self.stats["translate_ok"] += 1
                    else:
                        self.stats["translate_blocked"] += 1
                except Exception:
                    self.stats["translate_blocked"] += 1
            elif used == lang and self.paraphrase:
                try:
                    cand = self._llm(self.p_para.format(lang_name=lang_name(lang), text=text))
                    chk = fact_checker.check(cand, text, lang, self.names, own_id)
                    if chk["ok"]:
                        text = cand
                        self.stats["paraphrase_ok"] += 1
                    else:
                        self.stats["paraphrase_blocked"] += 1
                except Exception:
                    self.stats["paraphrase_blocked"] += 1
            parts.append({**p, "text": text, "lang": used, "template": p["text"]})
        if any(p["lang"] != lang for p in parts) and notice_once is not None and not notice_once.get("done") and lang != "en":
            fb = next(p["lang"] for p in parts if p["lang"] != lang)
            tpl, _ = self.template_for({"act": "language_fallback_notice", "slots": {}}, fb)
            if tpl:
                parts.insert(0, {"act": "language_fallback_notice", "lang": fb,
                                 "text": tpl.replace("{lang_name}", lang_name(lang))})
                notice_once["done"] = True
        text = " ".join(p["text"] for p in parts).strip()
        return {"text": text, "lang": parts[-1]["lang"] if parts else lang, "requested_lang": lang,
                "fallback": any(p["lang"] != lang for p in parts), "parts": parts}
