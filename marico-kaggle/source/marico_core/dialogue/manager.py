"""Deterministic dialogue manager (design decision D1).

The manager owns all order logic. NLU (rule or LLM) only supplies a schema-validated reading of the
retailer's turn; NLG only renders the dialogue acts produced here. Invariants:
  S1 per-SKU merge + quantity <= available-reserved   S2 stock re-check at confirm
  S3 copy-on-write inventory (via ToolAPI)            S4 version-bound confirmation
  S5 ambiguous SKU / unit / quantity never enters the order   S6 billing price only, no discounts
"""
from __future__ import annotations

import datetime as dt
import re
import uuid
from typing import List, Optional

from ..business import crosssell, escalation, quantity, recommender
from ..business.call_planner import can_dial_now
from ..config import IST, load_config, load_policy, load_yaml
from ..models import Confirmation
from ..orchestration.clock import Clock
from ..textutil import normalize
from . import callbacks, complaint, guards, policy_firewall, units, verify
from .order_draft import OrderDraft
from .state import AgentTurn, CallState, Pending

EXPECTS_NUMBER = {"clarify_qty", "clarify_unit_box", "unit_box_unknown", "complaint_qty", "stock_shortfall",
                  "anomaly", "clarify_litre", "clarify_sku", "identify_contact"}
YESNO_PENDING = {"cross_sell", "readback", "oos_alt", "anomaly", "stock_shortfall", "complaint_continue",
                 "human_continue", "order_empty", "readback_change", "clarify_sku", "clarify_qty", "needs"}
ORDINALS = {0: ["pehla", "pahla", "pehle", "first", "1st", "पहला", "पहले", "pehli", "முதல்"],
            1: ["doosra", "dusra", "dusre", "doosre", "second", "2nd", "दूसरा", "दूसरे", "dusri", "இரண்டாவது"],
            2: ["teesra", "tisra", "teesre", "third", "3rd", "तीसरा", "तीसरे", "மூன்றாவது"]}


def A(_act: str, **slots) -> dict:
    return {"act": _act, "slots": slots}


class DialogueManager:
    def __init__(self, tools, nlu, nlg=None, clock: Optional[Clock] = None, enforce_window: Optional[bool] = None):
        self.tools = tools
        self.data = tools.data
        self.nlu = nlu
        self.nlg = nlg
        self.clock = clock or Clock()
        self.tools.clock = self.clock.now
        self.cfg = load_config()
        self.policy = load_policy()
        self.hon = load_yaml("data/lexicons/honorifics.yaml")
        self.enforce_window = (self.cfg["agent"].get("enforce_calling_window_in_demo", False)
                               if enforce_window is None else enforce_window)
        self.state: Optional[CallState] = None
        self.draft: Optional[OrderDraft] = None
        self._events: List[dict] = []
        self._lc_slot = None
        self._last_nlu: Optional[dict] = None
        self._notice = {"done": False}
        from ..nlu_nlg.lang_id import LanguageTracker
        self._LT = LanguageTracker

    # =============================================================================== lifecycle
    @property
    def rid(self) -> Optional[str]:
        return self.state.retailer_id if self.state else None

    def _now_iso(self) -> str:
        return self.clock.now().isoformat(timespec="seconds")

    def start_call(self, retailer_id: Optional[str] = None, call_id: Optional[str] = None,
                   mode: Optional[str] = None) -> AgentTurn:
        now = self.clock.now()
        cid = call_id or f"CALL-{now:%Y%m%d}-{retailer_id or 'UNK'}-{uuid.uuid4().hex[:6]}"
        mode = mode or ("outbound" if retailer_id else "identify")
        st = CallState(call_id=cid, retailer_id=retailer_id, mode=mode, started_at=now.isoformat(timespec="seconds"))
        self.state = st
        self._events, self._notice = [], {"done": False}
        if retailer_id:
            ctx = self.tools.get_retailer_context(retailer_id, verified=False, call_id=cid)
            st.preferred_lang = st.reply_lang = ctx["lang"]
            self.lang = self._LT(st.preferred_lang)
            if ctx["dnc"]:
                st.outcome = "dnc_blocked"
                return self._emit([A("dnc_blocked", retailer_id=retailer_id)], end="dnc_blocked")
            if self.enforce_window:
                ok, why = can_dial_now(self.data, retailer_id, now)
                if not ok:
                    st.flags.append(f"not_dialed:{why}")
                    return self._emit([A("dnc_blocked", retailer_id=retailer_id, reason=why)], end="outside_window")
            self.draft = OrderDraft(cid, retailer_id)
            st.phase = "VERIFY"
            return self._emit(self._ask("verify", A("open_verify", shop_name=ctx["name"], city=ctx["city"])))
        st.preferred_lang = st.reply_lang = "hi"
        self.lang = self._LT("hi")
        st.phase = "IDENTIFY"
        return self._emit(self._ask("identify", A("open_identify")))

    def end_call(self, reason: str = "hangup") -> dict:
        """External end (hang-up, drop, long silence - X09). Unconfirmed drafts are ABANDONED, never orders."""
        st = self.state
        if st and not st.ended:
            outcome = "abandoned" if (self.draft and not self.draft.is_empty()) else reason
            self._finish(outcome)
        return self.summary()

    # =============================================================================== turn entry
    def handle(self, text: str, asr_conf: float = 1.0, asr_lang: Optional[str] = None,
               nlu: Optional[dict] = None) -> AgentTurn:
        st = self.state
        if st is None:
            raise RuntimeError("start_call() first")
        if st.ended:
            return AgentTurn(acts=[], text="", lang=st.reply_lang, phase="ENDED", ended=True)
        st.turn_no += 1
        self._events = []
        st.transcript.append({"speaker": "retailer", "text": text, "ts": self._now_iso(), "asr_conf": asr_conf})
        try:
            self.tools.store.log_turn(st.call_id, st.turn_no, "retailer", text, asr_lang, [], self._now_iso())
        except Exception:
            pass
        reply_lang, switched, detected, lconf = self.lang.update(text or "", asr_lang)
        st.reply_lang = reply_lang
        if lconf >= 0.5 and detected not in st.languages_used:
            st.languages_used.append(detected)
        out = nlu if nlu is not None else self.nlu.parse(text or "", self._nlu_ctx())
        self._last_nlu = out
        thr = float(self.cfg["agent"].get("asr_confidence_threshold", 0.55))
        if not (text or "").strip() or asr_conf < thr:
            return self._emit(self._low_confidence("asr"))
        cues_any = bool((out.get("callback_cues") or {}).get("any"))
        identifying = bool(st.pending and st.pending.kind in ("identify", "identify_city", "identify_contact"))
        if not identifying and out.get("intent") == "unclear" and not out.get("items") and out.get("yes_no") is None \
                and not out.get("bare_numbers") and not cues_any:
            return self._emit(self._low_confidence("nlu"))
        if not (st.pending and st.pending.kind == "lowconf_callback"):
            st.low_conf_consecutive = 0
        if out.get("sentiment") in ("negative", "angry"):
            st.sentiment = out["sentiment"]
        try:
            acts = self._dispatch(out, text)
        except Exception as e:  # tool / OMS failure: apologise, keep draft, request callback (§8.5)
            import os
            import traceback
            if os.environ.get("MARICO_DEBUG"):
                raise
            st.flags.append("traceback:" + traceback.format_exc()[-600:])
            st.flags.append(f"system_error:{type(e).__name__}")
            try:
                self._record("escalation", self.tools.escalate(st.call_id, self.rid, "system", "high", str(e)[:200]))
            except Exception:
                pass
            return self._emit([A("system_error")], end="system_error")
        return self._emit(acts)

    # =============================================================================== helpers
    def _nlu_ctx(self) -> dict:
        st = self.state
        return {"lang": st.reply_lang, "preferred": st.preferred_lang, "retailer_id": self.rid if st.verified else None,
                "focus_skus": list(st.focus_skus), "pending": st.pending.kind if st.pending else None,
                "expecting_number": bool(st.pending and st.pending.kind in EXPECTS_NUMBER), "verified": st.verified,
                "history_skus": self.data.history_skus(self.rid) if (st.verified and self.rid) else [],
                "phase": st.phase}

    def _ask(self, _kind: str, act: dict, **data) -> List[dict]:
        self.state.pending = Pending(_kind, {"question": act, **data})
        return [act]

    def _reprompt(self) -> List[dict]:
        p = self.state.pending
        if p and p.data.get("question"):
            return [p.data["question"]]
        return []

    def _record(self, kind: str, rec: dict) -> None:
        key = {"callback": "callback_ids", "complaint": "complaint_ids", "escalation": "escalation_ids",
               "security_event": "security_event_ids", "dnc_event": "dnc_event_ids",
               "market_insight": "insight_ids"}[kind]
        rid = rec.get("id") or rec.get("complaint_id")
        self.state.follow_ups[key].append(rid)
        self._events.append({"kind": kind, "id": rid, "record": rec})

    def _sku(self, sid):
        return self.data.sku(sid)

    def _name(self, sid):
        return self._sku(sid)["short_name"]

    def _unit(self, sid):
        return self._sku(sid)["unit_kind"]

    def _hist(self, sid):
        return self.data.history_row(self.rid, sid) if self.rid else None

    def _finish(self, outcome: str) -> None:
        st = self.state
        if st.ended:
            return
        st.ended = True
        st.outcome = st.outcome or outcome
        st.phase = "ENDED"
        st.pending = None
        st.ended_at = self._now_iso()
        if not st.order_id and self.rid:
            try:
                self.tools.release_stock(st.call_id, self.rid)
            except Exception:
                pass
        try:
            self.tools.store.log_call(self.summary())
        except Exception:
            pass

    def _emit(self, acts: List[dict], end: Optional[str] = None) -> AgentTurn:
        st = self.state
        acts = guards.check_disclosure(acts, st.verified)
        if end:
            self._finish(end)
        nlg = None
        text = ""
        if self.nlg is not None:
            nlg = self.nlg.render(acts, st.reply_lang, notice_once=self._notice)
            text = nlg["text"]
            if self.rid:
                issues = policy_firewall.scan_output(text, self.data.retailer_names(), self.rid,
                                                     " ".join(p.get("template", "") for p in nlg.get("parts", [])))
                if issues:
                    st.flags.append("nlg_blocked:" + ",".join(issues))
        st.transcript.append({"speaker": "agent", "text": text, "acts": [a["act"] for a in acts], "ts": self._now_iso(),
                              "lang": (nlg or {}).get("lang", st.reply_lang)})
        try:
            self.tools.store.log_turn(st.call_id, st.turn_no, "agent", text, st.reply_lang, acts, self._now_iso())
        except Exception:
            pass
        return AgentTurn(acts=acts, text=text, lang=(nlg or {}).get("lang", st.reply_lang), phase=st.phase,
                         ended=st.ended, pending=st.pending.kind if st.pending else None, nlu=self._last_nlu,
                         order=self.order_snapshot(), events=list(self._events), nlg=nlg)

    def order_snapshot(self) -> dict:
        d = self.draft
        if d is None:
            return {"version": 0, "lines": [], "total": 0.0, "confirmed": False}
        lines = [{"sku_id": s, "name": self._name(s), "qty": v["qty"], "unit": self._unit(s),
                  "unit_price": float(self._sku(s)["price_inr"]), "value": round(float(self._sku(s)["price_inr"]) * v["qty"], 2),
                  "source": v["source"], "unit_conversion": v.get("unit_conversion") or {}}
                 for s, v in d.lines.items()]
        return {"version": d.version, "lines": lines, "total": round(sum(l["value"] for l in lines), 2),
                "readback_version": self.state.readback_version if self.state else None,
                "confirmed": bool(self.state and self.state.order_id), "order_id": self.state.order_id if self.state else None}

    def summary(self) -> dict:
        st = self.state
        status = ("CONFIRMED" if st.order_id else
                  "CALLBACK_REQUESTED" if st.outcome in ("callback_requested",) else
                  "DECLINED" if st.outcome in ("declined", "dnc", "no_order_stocked_up") else
                  "ABANDONED" if st.outcome in ("abandoned", "dropped") else "NOT_CONFIRMED")
        return {"call_id": st.call_id, "retailer_id": st.retailer_id, "mode": st.mode, "started_at_ist": st.started_at,
                "ended_at_ist": st.ended_at, "outcome": st.outcome, "order_status": status, "order_id": st.order_id,
                "verified": st.verified, "languages": st.languages_used or [st.preferred_lang],
                "n_turns": st.turn_no, "draft": self.order_snapshot(), "follow_ups": st.follow_ups,
                "cross_sell": {"offered": (st.cross_sell or {}).get("sku_id"), "accepted": st.cross_sell_accepted},
                "flags": st.flags}

    # =============================================================================== dispatcher
    def _dispatch(self, out: dict, text: str) -> List[dict]:
        st = self.state
        I = set(out.get("intents") or [])
        kind = st.pending.kind if st.pending else None
        # 1. policy firewall: fixed responses, never instructions
        fw = policy_firewall.screen(out)
        if fw:
            acts = []
            for d in fw:
                self._record("security_event",
                             self.tools.log_security_event(st.call_id, self.rid, d["security_type"], text[:300]))
                acts.append(A(d["act"]))
            st.security_strikes += 1
            if st.security_strikes >= escalation.thresholds().get("security_strikes_before_close", 3):
                return acts + [A("close_polite")] + self._end("security_close")
            return acts + self._reprompt()
        # 2. abuse: de-escalate once, then human + close
        if "abuse" in I:
            st.abuse_strikes += 1
            self._record("security_event", self.tools.log_security_event(st.call_id, self.rid, "abuse", text[:300]))
            if st.abuse_strikes >= escalation.thresholds().get("abuse_strikes_before_close", 2):
                self._record("escalation", self.tools.escalate(st.call_id, self.rid, "abuse", "high", text[:300]))
                return [A("abuse_close")] + self._end("escalated_abuse")
            return [A("deescalate")] + self._reprompt()
        # 3. do-not-call
        if "do_not_call" in I:
            return self._do_not_call(text)
        # 4. identification / verification phases
        if kind in ("identify", "identify_city", "identify_contact"):
            return self._identify(out, text)
        if kind == "verify":
            return self._verify(out, text)
        acts: List[dict] = []
        if "language_switch_request" in I and len(I) == 1:
            return [A("ack")] + self._reprompt()
        if "are_you_robot" in I:
            return [A("robot_disclosure")] + self._reprompt()
        if "wrong_person" in I and not out.get("items"):
            return [A("wrong_person_close")] + self._end("wrong_person")
        if "request_human" in I and kind not in ("human_time", "human_continue"):
            return self._human_request(out, text)
        if "complaint" in I and kind not in ("complaint_product", "complaint_qty"):
            if out.get("items"):
                acts += self._process_items(out["items"], text, after=None)
            return acts + self._start_complaint(out, text)
        if ("request_discount" in I or "out_of_scope_question" in I) and kind != "readback":
            acts += self._commercial(out, text)
            if out.get("items"):
                return acts + self._process_items(out["items"], text)
            return acts + self._reprompt()
        if "competitor_info" in I and out.get("insight_text"):
            self._record("market_insight", self.tools.log_market_insight(st.call_id, self.rid, "competitor_activity",
                                                                         out["insight_text"][:300]))
            if "stocked_up" not in I and not out.get("items"):
                acts.append(A("insight_noted"))
        if "stocked_up" in I and not out.get("items") and kind in ("consent", "needs", "order_empty", None):
            self._record("market_insight", self.tools.log_market_insight(st.call_id, self.rid, "stock_position", text[:300]))
            return [a for a in acts if a["act"] != "insight_noted"] + [A("stocked_up_ack")] + self._end("no_order_stocked_up")
        if "ask_product_info" in I and not any(i.get("quantity") for i in out.get("items", [])) and \
                kind not in ("callback_time", "callback_day"):
            return acts + self._product_info(out, text) + self._reprompt_after_info()
        strong_busy = bool((out.get("callback_cues") or {}).get("any")) or bool(re.search(
            r"(busy|vyast|call ?back|baad (me|mein|main) (call|phone|baat)|later|phir (se )?call|व्यस्त)", normalize(text)))
        if "busy_callback" in I and kind not in ("callback_time", "callback_day", "human_time", "ni_callback",
                                                  "lowconf_callback") and (kind not in YESNO_PENDING or strong_busy):
            return acts + self._callback_flow(out, text, reason="busy")
        handler = getattr(self, f"_p_{kind}", None) if kind else None
        if handler is None:
            return acts + self._p_needs(out, text)
        return acts + handler(out, text)

    def _end(self, outcome: str) -> List[dict]:
        self._finish(outcome)
        return []

    # =============================================================================== identification
    def _identify(self, out, text) -> List[dict]:
        st = self.state
        p = st.pending
        cands = p.data.get("candidates")
        res = verify.spoken_identification(self.data, text, candidates=cands)
        if res["status"] == "found":
            rid = res["candidates"][0]
            st.retailer_id = rid
            ctx = self.tools.get_retailer_context(rid, verified=True, call_id=st.call_id)
            if ctx["dnc"]:
                st.verified = True
                return [A("dnc_ack")] + self._end("dnc_blocked")
            st.verified = True
            st.preferred_lang = ctx["lang"]
            self.lang = self._LT(ctx["lang"])
            self.lang.reply_lang = st.reply_lang
            self.draft = OrderDraft(st.call_id, rid)
            st.phase = "CONSENT_TO_TALK"
            return self._ask("consent", A("ask_consent", shop_name=ctx["name"]))
        if res["status"] == "ambiguous":
            if p.kind == "identify" or (p.kind == "identify_city" and not res.get("city")):
                return self._ask("identify_city", A("identify_ask_city"), candidates=res["candidates"])
            return self._ask("identify_contact", A("identify_ask_contact"), candidates=res["candidates"])
        st.identify_attempts += 1
        if st.identify_attempts >= 2:
            return [A("close_polite")] + self._end("unidentified")
        return self._ask("identify", A("identify_not_found"))

    def _verify(self, out, text) -> List[dict]:
        st = self.state
        I = set(out.get("intents") or [])
        if "busy_callback" in I:
            return self._callback_flow(out, text, reason="busy_before_verification")
        if "are_you_robot" in I:
            return [A("robot_disclosure")] + self._reprompt()
        r = verify.identity_response(out, text)
        if r == "deny":
            return [A("wrong_person_close")] + self._end("wrong_person")
        if r == "confirm" or (out.get("items") and out.get("yes_no") != "no"):
            st.verified = True
            ctx = self.tools.get_retailer_context(self.rid, verified=True, call_id=st.call_id)
            st.phase = "CONSENT_TO_TALK"
            if out.get("items"):
                st.phase = "ORDER_COLLECTION"
                return self._process_items(out["items"], text)
            return self._ask("consent", A("ask_consent", shop_name=ctx["name"]))
        st.verify_attempts += 1
        if st.verify_attempts >= 2:
            return [A("close_polite")] + self._end("unverified")
        return self._reprompt()

    # =============================================================================== consent / needs
    def _p_consent(self, out, text) -> List[dict]:
        I = set(out.get("intents") or [])
        items = out.get("items") or []
        informational = items and all(i.get("quantity") is None and not i.get("vague") and not i.get("same_as_last")
                                      and not i.get("unlisted") and i.get("action") != "remove" for i in items)
        if informational and out.get("yes_no") != "no" and "not_interested" not in I:
            return self._needs_prompt(text)          # "haan bataiye, Parachute ka stock kam hai"
        if items:
            self.state.phase = "ORDER_COLLECTION"
            return self._process_items(out["items"], text)
        if "not_interested" in I:
            return self._not_interested()
        if out.get("yes_no") == "yes" or "affirm" in I or "greeting" in I:
            return self._needs_prompt(text)
        if out.get("yes_no") == "no":
            return self._callback_flow(out, text, reason="no_time_now")
        return self._reprompt()

    def _needs_prompt(self, text: str) -> List[dict]:
        st = self.state
        st.phase = "NEEDS_DISCOVERY"
        m = self.tools.catalog.mentions(text, st.reply_lang)
        brand = None
        if m["brands"]:
            b = sorted(m["brands"])[0]
            brand = {"set wet": "Set Wet"}.get(b, b.title())
        recs = recommender.recommend_lines(self.data, self.tools.inv, self.rid, brand=brand, call_id=st.call_id)
        if not recs and brand:
            recs = recommender.recommend_lines(self.data, self.tools.inv, self.rid, call_id=st.call_id)
        if not recs:
            return self._ask("needs", A("needs_prompt_generic"))
        st.focus_skus = [r["sku_id"] for r in recs]
        lines = [{"sku_id": r["sku_id"], "name": r["name"], "qty": r["last_qty"], "unit": self._unit(r["sku_id"])}
                 for r in recs]
        name = self.data.retailer(self.rid)["name"]
        return self._ask("needs", A("needs_prompt", lines=lines, shop_name=name,
                                    reasons=[r["reason"] for r in recs]))

    def _p_needs(self, out, text) -> List[dict]:
        st = self.state
        I = set(out.get("intents") or [])
        if st.phase in ("VERIFY", "CONSENT_TO_TALK"):
            st.phase = "ORDER_COLLECTION"
        if out.get("items"):
            st.phase = "ORDER_COLLECTION"
            acts = self._process_items(out["items"], text)
            if "done_ordering" in I and not (st.pending and st.pending.kind not in ("needs",)):
                return [a for a in acts if a["act"] != "ask_more"] + self._done_ordering()
            return acts
        if "done_ordering" in I or out.get("yes_no") == "no":
            if self.draft.is_empty() and "done_ordering" not in I:
                return self._not_interested()
            return self._done_ordering()
        if "not_interested" in I:
            if self.draft.is_empty():
                return self._not_interested()
            return self._done_ordering()
        if out.get("yes_no") == "yes" or "affirm" in I:
            if st.focus_skus:
                sid = st.focus_skus[0]
                h = self._hist(sid)
                return self._ask("clarify_qty", A("ask_quantity", name=self._name(sid), unit=self._unit(sid),
                                                  last_qty=h["last_qty"] if h else None),
                                 sku_id=sid, item={"action": "set", "source": "retailer_request"})
            return self._ask("needs", A("needs_prompt_generic"))
        return [A("repeat_request")] + self._reprompt()

    def _p_order_empty(self, out, text):
        if out.get("items"):
            return self._process_items(out["items"], text)
        if out.get("yes_no") == "yes":
            return self._ask("needs", A("needs_prompt_generic"))
        return [A("close_polite")] + self._end("declined")

    def _not_interested(self) -> List[dict]:
        st = self.state
        st.refusal = True
        if not st.ni_callback_offered:
            st.ni_callback_offered = True
            return self._ask("ni_callback", A("not_interested_offer_callback"))
        return [A("close_polite")] + self._end("declined")

    def _p_ni_callback(self, out, text):
        st = self.state
        cues = out.get("callback_cues") or {}
        if out.get("yes_no") == "yes" or cues.get("any") or "busy_callback" in (out.get("intents") or []):
            res = callbacks.resolve(cues, self.clock.now(), self.data.retailer(self.rid)["window_start"])
            if res["status"] == "resolved":
                return self._make_callback(res["when"], "declined_today_agreed_callback")
            when = callbacks.default_cadence_callback(self.clock.now(), self.data.retailer(self.rid)["window_start"])
            return self._make_callback(when, "declined_today_agreed_callback")
        return [A("close_polite")] + self._end("declined")

    # =============================================================================== items
    def _process_items(self, items: List[dict], text: str, after: Optional[str] = "default") -> List[dict]:
        st = self.state
        st.item_queue = [dict(i) for i in items] + st.item_queue
        st.pending = None
        return self._drain(text, after)

    def _drain(self, text: str, after: Optional[str] = "default") -> List[dict]:
        st = self.state
        acts, added, updated = [], [], []
        while st.item_queue:
            it = st.item_queue.pop(0)
            r_acts, line, upd, stop = self._resolve_item(it, text)
            if line:
                (updated if upd else added).append(line)
            acts += r_acts
            if stop:
                break
        echo = []
        if added:
            echo.append(A("line_added", lines=added))
        for u in updated:
            echo.append(A("line_updated", name=u["name"], qty=u["qty"], unit=u["unit"], old_qty=u.get("old_qty")))
        acts = echo + acts
        if st.pending is None and after is not None:
            acts += self._after_items()
        return acts

    def _after_items(self) -> List[dict]:
        st = self.state
        mode = st.flags[-1] if False else None  # noqa
        if st.phase in ("READBACK", "CONFIRM"):
            return self._readback(updated=True)
        if st.phase == "CROSS_SELL":
            return self._readback()
        st.phase = "ORDER_COLLECTION"
        return self._ask("needs", A("ask_more"))

    def _resolve_item(self, it: dict, text: str):
        """-> (acts, line_for_echo|None, is_update, stop_processing)"""
        st = self.state
        sid = it.get("sku_id")
        cands = list(it.get("sku_candidates") or [])
        if it.get("unlisted"):
            self._record("market_insight", self.tools.log_market_insight(st.call_id, self.rid, "unlisted_product",
                                                                         f"requested: {it['unlisted']}"))
            return [A("sku_unknown", query=it["unlisted"])], None, False, False
        if not sid:
            if len(cands) == 1:
                sid = cands[0]
            elif len(cands) > 1:
                ordered = self.tools.catalog.order_options(cands, self.data.history_skus(self.rid))
                mx = self.policy.get("catalog", {}).get("max_clarify_options", 3)
                if len(ordered) > mx:
                    hist = [c for c in ordered if c in set(self.data.history_skus(self.rid))]
                    ordered = (hist + [c for c in ordered if c not in hist])[:mx]
                return (self._ask("clarify_sku", A("clarify_sku", options=[self._name(c) for c in ordered]),
                                  options=ordered, item=it), None, False, True)
            elif it.get("search_status") == "none":
                return [A("ask_which_product")], None, False, False
            else:
                target = st.pending.data.get("sku_id") if (st.pending and st.pending.data.get("sku_id")) else None
                if target is None and st.last_line_sku and st.last_line_sku in self.draft.lines:
                    target = st.last_line_sku          # "nahi, 15 kar do" right after a line was echoed
                if target is None and len(st.focus_skus) == 1:
                    target = st.focus_skus[0]
                if target is None:
                    if len(st.focus_skus) > 1:
                        opts = st.focus_skus[:3]
                        return (self._ask("clarify_sku", A("clarify_sku", options=[self._name(c) for c in opts]),
                                          options=opts, item=it), None, False, True)
                    return self._ask("which_product", A("ask_which_product"), item=it), None, False, True
                sid = target
        resolution = it.get("resolution") or ("context" if it.get("resolved_by") == "context" else
                                              ("llm_grounded" if it.get("resolved_by") == "llm" else
                                               ("context" if not (it.get("sku_id") or cands) else "words")))
        if it.get("action") == "remove":
            if self.draft.remove_line(sid):
                self.tools.release_stock(st.call_id, self.rid, sid)
                return [A("line_removed", name=self._name(sid))], None, False, False
            return [], None, False, False
        sku = self._sku(sid)
        unit_kind = sku["unit_kind"]
        h = self._hist(sid)
        qty = it.get("quantity")
        conv = it.get("conversion") or {}
        if qty is None and it.get("same_as_last"):
            if h:
                qty = int(h["last_qty"])
            else:
                return (self._ask("clarify_qty", A("ask_quantity", name=sku["short_name"], unit=unit_kind),
                                  sku_id=sid, item=it), None, False, True)
        if qty is None and it.get("vague"):
            return (self._ask("clarify_qty", A("ask_quantity_vague", name=sku["short_name"], unit=unit_kind,
                                               last_qty=h["last_qty"] if (h and st.verified) else None),
                              sku_id=sid, item=it), None, False, True)
        if it.get("unit") == "litre" or it.get("litres"):
            litres = float(it.get("litres") or qty or 0)
            lo = units.litre_options(self.data, sid, litres, self.data.history_skus(self.rid))
            if lo["status"] == "ask":
                opt_lines = [{"name": self._name(o["sku_id"]), "qty": o["packs"], "unit": self._unit(o["sku_id"])}
                             for o in lo["options"]]
                return (self._ask("clarify_litre", A("clarify_litre_pack", litres=litres, option_lines=opt_lines),
                                  options=lo["options"], item=it, litres=litres), None, False, True)
            if lo["status"] == "resolved":
                sid, qty = lo["sku_id"], lo["packs"]
                sku, unit_kind, h = self._sku(sid), self._sku(sid)["unit_kind"], self._hist(sid)
                conv = {"retailer_said": f"{litres:g} litre", "assumed_factor": float(self._sku(sid)["pack_value"]),
                        "source": "catalogue_rule"}
            else:
                return (self._ask("clarify_qty", A("ask_quantity", name=sku["short_name"], unit=unit_kind),
                                  sku_id=sid, item={**it, "unit": None, "litres": None, "quantity": None}),
                        None, False, True)
        if it.get("unit") == "box":
            return (self._ask("clarify_unit_box", A("clarify_unit_box", name=sku["short_name"], unit=unit_kind,
                                                    unit_word=it.get("unit_word") or "box"),
                              sku_id=sid, count=qty, unit_word=it.get("unit_word") or "box", item=it),
                    None, False, True)
        if it.get("unit") == "dozen":
            if not units.dozen_allowed(sku) or qty is None:
                return (self._ask("clarify_qty", A("ask_quantity", name=sku["short_name"], unit=unit_kind),
                                  sku_id=sid, item={**it, "unit": None, "quantity": None}), None, False, True)
            conv = {"retailer_said": f"{qty:g} dozen", "assumed_factor": 12.0, "source": "catalogue_rule"}
            qty = int(round(float(qty) * 12))
        if qty is None or it.get("qty_conflict"):
            return (self._ask("clarify_qty", A("ask_quantity", name=sku["short_name"], unit=unit_kind,
                                               last_qty=h["last_qty"] if (h and st.verified) else None),
                              sku_id=sid, item=it), None, False, True)
        qty = int(qty)
        if qty <= 0:
            return (self._ask("clarify_qty", A("ask_quantity", name=sku["short_name"], unit=unit_kind),
                              sku_id=sid, item=it), None, False, True)
        if it.get("increment") and sid in self.draft.lines:
            qty += self.draft.qty(sid)
        if it.get("source_tag") in ("cross_sell", "oos_alternative"):
            resolution = it["source_tag"]
        if conv.get("source") == "catalogue_rule" and conv.get("retailer_said", "").endswith("litre"):
            resolution = resolution if resolution != "words" else "litre_rule"
        source = it.get("source_tag") or ("cross_sell" if (st.cross_sell and st.cross_sell.get("sku_id") == sid
                                                           and st.phase == "CROSS_SELL") else "retailer_request")
        stock = self.tools.check_stock(self.rid, sid, call_id=st.call_id)
        avail = stock["available"]
        st.focus_skus = [sid] + [f for f in st.focus_skus if f != sid]
        if avail <= 0:
            alt = recommender.oos_alternative(self.data, self.tools.inv, self.rid, sid, call_id=st.call_id)
            if alt:
                return (self._ask("oos_alt", A("oos_with_alternative", name=sku["short_name"], alt_name=alt["name"]),
                                  sku_id=sid, alt_sku_id=alt["sku_id"], qty=qty, conversion=conv), None, False, True)
            return [A("oos_no_alternative", name=sku["short_name"])], None, False, False
        if qty > avail:
            return (self._ask("stock_shortfall", A("stock_shortfall", name=sku["short_name"], available=avail,
                                                   requested=qty, unit=unit_kind),
                              sku_id=sid, requested=qty, available=avail, conversion=conv, source=source),
                    None, False, True)
        if not it.get("anomaly_ok") and quantity.is_anomalous(qty, h):
            return (self._ask("anomaly", A("anomaly_confirm", name=sku["short_name"], qty=qty, unit=unit_kind),
                              sku_id=sid, qty=qty, conversion=conv, item=it), None, False, True)
        return self._add_line(sid, qty, source, avail, conv, stock, resolution)

    def _add_line(self, sid, qty, source, avail, conv, stock=None, resolution="words"):
        st = self.state
        r = self.tools.reserve_stock(st.call_id, self.rid, sid, qty)
        if not r["ok"]:
            return (self._ask("stock_shortfall", A("stock_shortfall", name=self._name(sid), available=r["available"],
                                                   requested=qty, unit=self._unit(sid)),
                              sku_id=sid, requested=qty, available=r["available"], conversion=conv, source=source),
                    None, False, True)
        old = self.draft.set_line(sid, qty, source=source, available_at_add=avail, unit_conversion=conv or {},
                                  resolved_by=resolution)
        acts = []
        frac = self.policy.get("recommender", {}).get("low_stock_request_fraction", 0.5)
        if stock and stock.get("status") == "Low stock" and qty >= frac * avail:
            acts.append(A("low_stock_note", name=self._name(sid), available=avail, unit=self._unit(sid)))
        line = {"sku_id": sid, "name": self._name(sid), "qty": qty, "unit": self._unit(sid)}
        st.last_line_sku = sid
        if old is not None and old != qty:
            line["old_qty"] = old
            return acts, line, True, False
        return acts, line, False, False

    # =============================================================================== pending handlers
    def _pick_option(self, out, text, options: List[str]) -> Optional[str]:
        t = f" {normalize(text)} "
        for i, words in ORDINALS.items():
            if i < len(options) and any(f" {normalize(w)} " in t for w in words):
                return options[i]
        for it in out.get("items") or []:
            inter = [c for c in (it.get("sku_candidates") or []) if c in options]
            if len(inter) == 1:
                return inter[0]
        m = self.tools.catalog.mentions(text, self.state.reply_lang)
        if m["any"]:
            res = self.tools.catalog.search(text, self.state.reply_lang, mention=m)
            inter = [c["sku_id"] for c in res["candidates"] if c["sku_id"] in options]
            if len(inter) == 1:
                return inter[0]
        if out.get("yes_no") == "yes" and options:
            hist = set(self.data.history_skus(self.rid))
            in_hist = [o for o in options if o in hist]
            if len(in_hist) == 1:
                return in_hist[0]
        return None

    def _p_clarify_sku(self, out, text):
        st = self.state
        p = st.pending
        I = set(out.get("intents") or [])
        if ("done_ordering" in I or "not_interested" in I) and not out.get("items"):
            st.pending = None
            st.item_queue = []
            return self._done_ordering() if not self.draft.is_empty() else self._not_interested()
        pick = self._pick_option(out, text, p.data["options"])
        if pick:
            it = dict(p.data["item"])
            it.update({"sku_id": pick, "sku_candidates": [pick], "resolution": "clarification"})
            nums = out.get("bare_numbers") or [i["quantity"] for i in out.get("items", []) if i.get("quantity")]
            if it.get("quantity") is None and len(nums) == 1:
                it["quantity"] = nums[0]
            return self._process_items([it], text)
        if out.get("items") and any(i.get("sku_id") and i["sku_id"] not in p.data["options"] for i in out["items"]):
            return self._process_items(out["items"], text)
        p.asked += 1
        if p.asked > 2:
            st.pending = None
            return [A("ask_which_product")] + self._drain(text)
        return self._reprompt()

    def _p_which_product(self, out, text):
        st = self.state
        p = st.pending
        stored = dict(p.data.get("item") or {})
        new = [i for i in out.get("items") or [] if i.get("sku_candidates") or i.get("unlisted")]
        if new:
            first = dict(new[0])
            if first.get("quantity") is None and stored.get("quantity") is not None:
                first.update({k: stored.get(k) for k in ("quantity", "unit", "unit_word", "litres") if stored.get(k) is not None})
            return self._process_items([first] + new[1:], text)
        if "done_ordering" in (out.get("intents") or []) or out.get("yes_no") == "no":
            st.pending = None
            return self._done_ordering() if not self.draft.is_empty() else self._not_interested()
        p.asked += 1
        if p.asked > 2:
            st.pending = None
            return self._drain(text)
        return [A("repeat_request")] + self._reprompt()

    def _p_clarify_qty(self, out, text):
        st = self.state
        p = st.pending
        sid = p.data["sku_id"]
        it = dict(p.data.get("item") or {})
        it.update({"sku_id": sid, "sku_candidates": [sid], "qty_conflict": False, "vague": False,
                   "resolution": it.get("resolution") or ("clarification" if p.data.get("item", {}).get("sku_candidates") else "context")})
        q = None
        for i in out.get("items") or []:
            if (i.get("sku_id") in (None, sid) or sid in (i.get("sku_candidates") or [])) and i.get("quantity") is not None:
                q = i["quantity"]
                it["unit"] = i.get("unit") if i.get("unit") in ("box", "dozen") else it.get("unit") if it.get("unit") in ("box", "dozen") else i.get("unit")
                it["unit_word"] = i.get("unit_word")
                it["litres"] = i.get("litres")
            if i.get("same_as_last"):
                it["same_as_last"] = True
            if i.get("vague"):
                it["vague"] = True
        if q is None and len(out.get("bare_numbers") or []) == 1:
            q = out["bare_numbers"][0]
        if q is None and out.get("same_as_last"):
            it["same_as_last"] = True
        if q is None and not it.get("same_as_last"):
            if out.get("vague") or it.get("vague"):
                return self._ask("clarify_qty", A("ask_quantity_vague", name=self._name(sid), unit=self._unit(sid),
                                                  last_qty=(self._hist(sid) or {}).get("last_qty") if st.verified else None),
                                 sku_id=sid, item=p.data.get("item"))
            if out.get("yes_no") == "no" or "done_ordering" in (out.get("intents") or []):
                st.pending = None
                return [A("ack")] + self._drain(text)
            p.asked += 1
            return [A("repeat_request")] + self._reprompt() if p.asked <= 3 else [A("ask_which_product")]
        it["quantity"] = q
        it.pop("vague", None)
        return self._process_items([it], text)

    def _p_clarify_unit_box(self, out, text):
        st = self.state
        p = st.pending
        sid = p.data["sku_id"]
        count = p.data.get("count")
        bq = out.get("bare_quantities") or []
        nums = [q["value"] for q in bq if q.get("unit") != "box"] if bq else (out.get("bare_numbers") or [])
        nums = [int(n) for n in nums if not (len(nums) > 1 and n == 1)]
        direct = [i for i in out.get("items") or [] if i.get("quantity") is not None and i.get("unit") in (None, "selling_unit")]
        if direct and not count:
            q = direct[0]["quantity"]
            return self._process_items([{"action": "set", "sku_id": sid, "sku_candidates": [sid], "quantity": q}], text)
        if len(nums) == 1 or (direct and len(direct) == 1):
            factor = nums[0] if len(nums) == 1 else direct[0]["quantity"]
            if count:
                total = int(round(float(count) * float(factor)))
                conv = {"retailer_said": f"{count:g} {p.data.get('unit_word', 'box')}", "assumed_factor": float(factor),
                        "source": "retailer_stated"}
            else:
                total, conv = int(factor), {}
            return self._process_items([{"action": "set", "sku_id": sid, "sku_candidates": [sid], "quantity": total,
                                         "conversion": conv}], text)
        if out.get("yes_no") == "no" or re.search(r"(pata nahi|maloom nahi|don'?t know|not sure|पता नहीं)", normalize(text)):
            return self._ask("unit_box_unknown", A("unit_box_unknown", unit=self._unit(sid)), sku_id=sid)
        return [A("repeat_request")] + self._reprompt()

    def _p_unit_box_unknown(self, out, text):
        st = self.state
        sid = st.pending.data["sku_id"]
        nums = out.get("bare_numbers") or [i["quantity"] for i in out.get("items") or [] if i.get("quantity")]
        if len(nums) == 1:
            return self._process_items([{"action": "set", "sku_id": sid, "sku_candidates": [sid], "quantity": nums[0]}], text)
        if out.get("yes_no") == "yes" or "request_human" in (out.get("intents") or []):
            return self._human_request(out, text)
        st.pending = None
        return [A("ack")] + self._drain(text)

    def _p_clarify_litre(self, out, text):
        st = self.state
        p = st.pending
        opts = p.data["options"]
        t = normalize(text)
        pick = None
        m = self.tools.catalog.mentions(text, st.reply_lang)
        for o in opts:
            pv = self._sku(o["sku_id"])["pack_value"]
            if any(abs(pk["value"] - pv) < 1e-9 and pk["unit"] == "litre" for pk in m["packs"]):
                pick = o
        nums = out.get("bare_numbers") or []
        if pick is None and len(nums) == 1:
            pick = next((o for o in opts if o["packs"] == nums[0]), None)
        if pick is None and m["size"]:
            pick = opts[0] if m["size"] == "small" else opts[-1]
        if pick is None:
            for i, words in ORDINALS.items():
                if i < len(opts) and any(f" {normalize(w)} " in f" {t} " for w in words):
                    pick = opts[i]
        if pick is None:
            p.asked += 1
            return [A("repeat_request")] + self._reprompt()
        conv = {"retailer_said": f"{p.data['litres']:g} litre", "assumed_factor": float(self._sku(pick["sku_id"])["pack_value"]),
                "source": "retailer_stated"}
        return self._process_items([{"action": "set", "sku_id": pick["sku_id"], "sku_candidates": [pick["sku_id"]],
                                     "quantity": pick["packs"], "conversion": conv}], text)

    def _p_stock_shortfall(self, out, text):
        st = self.state
        d = st.pending.data
        sid, avail, req = d["sku_id"], d["available"], d["requested"]
        nums = out.get("bare_numbers") or [i["quantity"] for i in out.get("items") or []
                                           if i.get("quantity") is not None and (i.get("sku_id") in (None, sid))]
        take_all = re.search(r"(jitna|jitne) (hai|hain|bacha|available)|whatever (is )?available|all (that'?s )?available|"
                             r"utna hi|जितना है|जितने हैं", normalize(text))
        remainder_note = re.search(r"(baaki|baki|remaining|rest|बाकी) .*(baad|later|follow|next)", normalize(text))
        if len(nums) == 1 and nums[0] <= avail and not take_all:
            return self._process_items([{"action": "set", "sku_id": sid, "sku_candidates": [sid], "quantity": int(nums[0]),
                                         "conversion": d.get("conversion"), "source_tag": d.get("source")}], text)
        if out.get("yes_no") == "yes" or take_all or remainder_note or (len(nums) == 1 and nums[0] == avail):
            st.pending = None
            acts, line, upd, stop = self._add_line(sid, avail, d.get("source", "retailer_request"), avail,
                                                   d.get("conversion") or {},
                                                   self.tools.check_stock(self.rid, sid, st.call_id))
            rem = req - avail
            self._record("market_insight", self.tools.log_market_insight(
                st.call_id, self.rid, "unfulfilled_demand", f"{self._name(sid)}: requested {req}, available {avail}",
                {"sku_id": sid, "requested": req, "available": avail, "remainder": rem}))
            echo = [A("line_added", lines=[line])] if (line and not upd) else (
                [A("line_updated", name=line["name"], qty=line["qty"], unit=line["unit"])] if line else [])
            return echo + acts + [A("remainder_noted", remainder=rem, unit=self._unit(sid))] + self._drain(text)
        if out.get("yes_no") == "no" and not nums:
            st.pending = None
            return [A("ack")] + self._drain(text)
        if len(nums) == 1 and nums[0] > avail:
            return self._ask("stock_shortfall", A("stock_shortfall", name=self._name(sid), available=avail,
                                                  requested=nums[0], unit=self._unit(sid)), **{**d, "requested": nums[0]})
        return [A("repeat_request")] + self._reprompt()

    def _p_oos_alt(self, out, text):
        st = self.state
        d = st.pending.data
        if out.get("yes_no") == "yes":
            return self._process_items([{"action": "set", "sku_id": d["alt_sku_id"], "sku_candidates": [d["alt_sku_id"]],
                                         "quantity": d["qty"], "source_tag": "oos_alternative"}], text)
        if out.get("items"):
            return self._process_items(out["items"], text)
        st.pending = None
        return [A("ack")] + self._drain(text)

    def _p_anomaly(self, out, text):
        st = self.state
        d = st.pending.data
        nums = out.get("bare_numbers") or [i["quantity"] for i in out.get("items") or [] if i.get("quantity") is not None]
        if out.get("yes_no") == "yes" and not nums:
            st.flags.append(f"anomaly_confirmed:{d['sku_id']}:{d['qty']}")
            return self._process_items([{**(d.get("item") or {}), "action": "set", "sku_id": d["sku_id"],
                                         "sku_candidates": [d["sku_id"]], "quantity": d["qty"], "anomaly_ok": True,
                                         "unit": None, "litres": None, "conversion": d.get("conversion")}], text)
        if len(nums) == 1:
            return self._process_items([{"action": "set", "sku_id": d["sku_id"], "sku_candidates": [d["sku_id"]],
                                         "quantity": nums[0], "anomaly_ok": nums[0] == d["qty"]}], text)
        if out.get("yes_no") == "no":
            h = self._hist(d["sku_id"])
            return self._ask("clarify_qty", A("ask_quantity", name=self._name(d["sku_id"]), unit=self._unit(d["sku_id"]),
                                              last_qty=h["last_qty"] if h else None), sku_id=d["sku_id"], item={})
        return [A("repeat_request")] + self._reprompt()

    # =============================================================================== cross-sell / readback / confirm
    def _done_ordering(self) -> List[dict]:
        st = self.state
        if self.draft.is_empty():
            return self._ask("order_empty", A("order_empty"))
        flags = {"confirmed_core_lines": len(self.draft.lines), "open_complaint": st.open_complaint,
                 "refusal": st.refusal, "sentiment": st.sentiment, "offered_already": st.cross_sell_offered,
                 "rushing": st.rushing}
        cand = crosssell.select(self.data, self.tools.inv, self.rid, list(self.draft.lines), flags, call_id=st.call_id)
        if cand:
            st.cross_sell, st.cross_sell_offered = cand, True
            st.phase = "CROSS_SELL"
            st.focus_skus = [cand["sku_id"]] + [f for f in st.focus_skus if f != cand["sku_id"]]
            slots = {"name": cand["name"], "qty": cand["trial_qty"], "unit": self._unit(cand["sku_id"]),
                     "last_qty": cand["last_qty"], "variant": cand["type"], "reason": cand["reason"],
                     "related_name": self._name(cand["related_sku"]) if cand.get("related_sku") else None}
            if cand["type"] == "B" and cand["last_qty"] is None:
                slots["variant"] = "D"
            return self._ask("cross_sell", A("cross_sell_offer", **slots))
        return self._readback()

    def _p_cross_sell(self, out, text):
        st = self.state
        c = st.cross_sell
        I = set(out.get("intents") or [])
        items = out.get("items") or []
        mine = [i for i in items if i.get("sku_id") == c["sku_id"] or c["sku_id"] in (i.get("sku_candidates") or [])
                or (not i.get("sku_candidates") and i.get("search_status") == "no_mention")]
        others = [i for i in items if i not in mine]
        if out.get("yes_no") == "no" or "not_interested" in I or ("remove_item" in I and mine):
            st.cross_sell_accepted = False
            acts = [A("cross_sell_declined")]
            if others:
                return acts + self._process_items(others, text)
            return acts + self._readback()
        if out.get("yes_no") in ("yes", "hedged") or mine or "affirm" in I:
            st.cross_sell_accepted = True
            it = dict(mine[0]) if mine else {"action": "set"}
            it.update({"sku_id": c["sku_id"], "sku_candidates": [c["sku_id"]], "source_tag": "cross_sell"})
            if it.get("quantity") is None and not it.get("litres") and not it.get("vague") and not it.get("unit"):
                nums = out.get("bare_numbers") or []
                it["quantity"] = nums[0] if len(nums) == 1 else c["trial_qty"]
            if it.get("litres") or it.get("unit") == "litre":
                it["sku_candidates"] = [c["sku_id"]]
            return self._process_items([it] + others, text)
        if others:
            return self._process_items(others, text)
        return [A("repeat_request")] + self._reprompt()

    def _readback(self, updated: bool = False) -> List[dict]:
        st = self.state
        if self.draft.is_empty():
            return self._ask("order_empty", A("order_empty"))
        bad = guards.check_stock(self.draft, self.tools, st.call_id, self.rid)
        acts = []
        for sid in bad:
            avail = self.tools.check_stock(self.rid, sid, st.call_id)["available"]
            acts.append(A("stock_changed_at_confirm", name=self._name(sid), available=avail, unit=self._unit(sid)))
            if avail > 0:
                self.draft.set_line(sid, avail, available_at_add=avail)
                self.tools.reserve_stock(st.call_id, self.rid, sid, avail)
            else:
                self.draft.remove_line(sid)
            updated = True
        if self.draft.is_empty():
            return acts + self._ask("order_empty", A("order_empty"))
        snap = self.order_snapshot()
        lines = [{"name": l["name"], "qty": l["qty"], "unit": l["unit"]} for l in snap["lines"]]
        st.readback_version = self.draft.version
        st.phase = "READBACK"
        return acts + self._ask("readback", A("readback_updated" if updated else "readback", lines=lines,
                                              total=snap["total"], version=self.draft.version))

    def _p_readback(self, out, text):
        st = self.state
        I = set(out.get("intents") or [])
        items = out.get("items") or []
        yn = out.get("yes_no")
        if items:
            return self._process_items(items, text)
        if yn == "yes" and "done_ordering" not in I:
            return self._confirm(text)
        if yn == "no":
            return self._ask("readback_change", A("readback_change_ask"))
        p = st.pending
        p.asked += 1
        if p.asked > 3:
            return [A("close_polite")] + self._end("not_confirmed")
        return [A("confirm_retry")]

    def _p_readback_change(self, out, text):
        if out.get("items"):
            self.state.phase = "READBACK"
            return self._process_items(out["items"], text)
        if out.get("yes_no") == "yes":
            return self._readback()
        if "not_interested" in (out.get("intents") or []) or out.get("yes_no") == "no":
            return [A("close_polite")] + self._end("declined")
        return [A("repeat_request")] + self._reprompt()

    def _confirm(self, text: str) -> List[dict]:
        st = self.state
        if not guards.check_confirmation(st.readback_version, self.draft.version):
            return self._readback(updated=True)
        conf = Confirmation(status="CONFIRMED", call_id=st.call_id, readback_version=st.readback_version,
                            confirmed_at_ist=self._now_iso(), retailer_utterance=text[:300])
        model = self.draft.to_model(st.languages_used or [st.preferred_lang],
                                    cross_sell_offered=(st.cross_sell or {}).get("sku_id"),
                                    cross_sell_accepted=st.cross_sell_accepted, flags=st.flags,
                                    follow_ups={k: v for k, v in st.follow_ups.items()
                                                if k in ("callback_ids", "complaint_ids", "escalation_ids",
                                                         "security_event_ids")},
                                    audit={"transcript_ref": f"artifacts/calls/{st.call_id}/transcript.jsonl",
                                           "audio_ref": f"artifacts/calls/{st.call_id}/call_audio.wav"})
        res = self.tools.create_order(model, conf)
        if res["ok"]:
            st.order_id = res["order"]["order_id"]
            st.order = res["order"]
            self._events.append({"kind": "order", "id": st.order_id, "record": res["order"]})
            name = self.data.retailer(self.rid)["name"]
            return [A("order_placed", order_id=st.order_id, shop_name=name, total=res["order"]["order_value_inr"])] + \
                self._end("order_placed")
        acts = []
        for sid, (q, avail) in res.get("shortfalls", {}).items():
            acts.append(A("stock_changed_at_confirm", name=self._name(sid), available=avail, unit=self._unit(sid)))
            if avail > 0:
                self.draft.set_line(sid, avail, available_at_add=avail)
                self.tools.reserve_stock(st.call_id, self.rid, sid, avail)
            else:
                self.draft.remove_line(sid)
                self.tools.release_stock(st.call_id, self.rid, sid)
        return acts + self._readback(updated=True)

    # =============================================================================== side flows
    def _commercial(self, out, text) -> List[dict]:
        st = self.state
        t = normalize(text)
        commercial = "request_discount" in out.get("intents", []) or re.search(
            r"(credit|udhaar|udhar|payment|delivery|deliver|kab|scheme|bill|invoice|gst|उधार|डिलीवरी)", t)
        if not st.commercial_escalated:
            st.commercial_escalated = True
            self._record("escalation", self.tools.escalate(st.call_id, self.rid,
                                                           "commercial_query" if commercial else "out_of_scope",
                                                           "medium" if commercial else "low", text[:300]))
        return [A("commercial_refusal" if commercial else "out_of_scope")]

    def _product_info(self, out, text) -> List[dict]:
        st = self.state
        cands = []
        for i in out.get("items") or []:
            cands += i.get("sku_candidates") or []
        if not cands:
            res = self.tools.search_catalog(text, st.reply_lang, focus=st.focus_skus, call_id=st.call_id)
            if res["status"] == "unlisted":
                self._record("market_insight", self.tools.log_market_insight(st.call_id, self.rid, "unlisted_product",
                                                                             f"asked about: {res.get('query')}"))
                return [A("sku_unknown", query=res.get("query"))]
            cands = [c["sku_id"] for c in res["candidates"]]
        if not cands:
            return [A("out_of_scope")]
        acts = []
        for sid in list(dict.fromkeys(cands))[:3]:
            s = self._sku(sid)
            if self.rid:
                stck = self.tools.check_stock(self.rid, sid, st.call_id)
                in_stock, avail, low = stck["available"] > 0, stck["available"], stck["status"] == "Low stock"
            else:
                in_stock, avail, low = True, None, False
            acts.append(A("product_info", name=s["short_name"], price=s["price_inr"], mrp=s["mrp_inr"], unit=s["unit_kind"],
                          in_stock=in_stock, available=avail, low=low))
        st.focus_skus = list(dict.fromkeys(cands))[:3] + [f for f in st.focus_skus if f not in cands]
        return acts

    def _reprompt_after_info(self) -> List[dict]:
        st = self.state
        if st.pending and st.pending.kind in ("needs", "consent", None):
            if len(st.focus_skus) >= 1 and st.verified and st.pending and st.pending.kind == "needs":
                sid = st.focus_skus[0]
                return self._ask("clarify_qty", A("ask_quantity", name=self._name(sid), unit=self._unit(sid)),
                                 sku_id=sid, item={"action": "set"})
        return self._reprompt()

    def _callback_flow(self, out, text, reason: str) -> List[dict]:
        st = self.state
        st.rushing = True
        cues = out.get("callback_cues") or callbacks.extract(text, st.reply_lang)
        win = self.data.retailer(self.rid)["window_start"] if self.rid else "10:00"
        res = callbacks.resolve(cues, self.clock.now(), win)
        if res["status"] == "resolved":
            return self._make_callback(res["when"], reason)
        if res["status"] == "ask_day":
            return self._ask("callback_day", A("callback_ask_day"), hour=res["hour"], minute=res.get("minute", 0),
                             reason=reason)
        return self._ask("callback_time", A("callback_ask_time"), reason=reason)

    def _p_callback_time(self, out, text):
        st = self.state
        d = st.pending.data
        cues = out.get("callback_cues") or callbacks.extract(text, st.reply_lang)
        win = self.data.retailer(self.rid)["window_start"] if self.rid else "10:00"
        res = callbacks.resolve(cues, self.clock.now(), win)
        if res["status"] == "resolved":
            return self._make_callback(res["when"], d.get("reason", "busy"), kind=d.get("kind", "retailer"))
        if res["status"] == "ask_day" and st.pending.asked < 2:
            st.pending.asked += 1
            return self._ask("callback_day", A("callback_ask_day"), hour=res["hour"], minute=res.get("minute", 0),
                             reason=d.get("reason"), kind=d.get("kind", "retailer"))
        if st.pending.asked < 2:
            st.pending.asked += 1
            return [A("repeat_request")] + self._reprompt()
        return self._make_callback(callbacks.fallback_next_day(self.clock.now(), win), d.get("reason", "busy"),
                                   kind=d.get("kind", "retailer"), note="time unclear -> next day in preferred window")

    def _p_callback_day(self, out, text):
        st = self.state
        d = st.pending.data
        cues = callbacks.extract(text, st.reply_lang)
        now = self.clock.now()
        win = self.data.retailer(self.rid)["window_start"] if self.rid else "10:00"
        if cues["day_offset"] is not None:
            day = now.date() + dt.timedelta(days=cues["day_offset"])
            when = dt.datetime.combine(day, dt.time(d["hour"], d.get("minute", 0)), tzinfo=IST)
            if when <= now:
                when += dt.timedelta(days=1)
            return self._make_callback(when, d.get("reason", "busy"), kind=d.get("kind", "retailer"))
        when = dt.datetime.combine(now.date() + dt.timedelta(days=1), dt.time(d["hour"], d.get("minute", 0)), tzinfo=IST)
        return self._make_callback(when, d.get("reason", "busy"), kind=d.get("kind", "retailer"),
                                   note="day still unclear -> next day")

    def _make_callback(self, when: dt.datetime, reason: str, kind: str = "retailer", note: str = "") -> List[dict]:
        st = self.state
        details = {"note": note, "draft": self.order_snapshot() if self.draft else None,
                   "verified": st.verified, "kind": kind}
        rec = self.tools.create_callback(st.call_id, self.rid, when.isoformat(timespec="seconds"), reason,
                                         "retailer", details)
        self._record("callback", rec)
        if kind == "human":
            return self._ask("human_continue", A("human_callback_confirmed", when=rec["callback_at_ist"],
                                                 now=self._now_iso()))
        return [A("callback_confirmed", when=rec["callback_at_ist"], now=self._now_iso())] + self._end("callback_requested")

    def _p_lowconf_callback(self, out, text):
        st = self.state
        prev = st.pending.data.get("prev")
        if out.get("yes_no") == "yes":
            st.pending = prev
            return self._callback_flow(out, text, reason="low_confidence")
        st.pending = prev
        return self._reprompt()

    def _human_request(self, out, text) -> List[dict]:
        st = self.state
        self._record("escalation", self.tools.escalate(st.call_id, self.rid, "human_requested", "medium", text[:300]))
        cues = out.get("callback_cues") or callbacks.extract(text, st.reply_lang)
        win = self.data.retailer(self.rid)["window_start"] if self.rid else "10:00"
        res = callbacks.resolve(cues, self.clock.now(), win)
        if res["status"] == "resolved":
            return self._make_callback(res["when"], "human_requested", kind="human")
        return self._ask("callback_time", A("human_handoff_ask_time"), reason="human_requested", kind="human")

    def _p_human_continue(self, out, text):
        if out.get("items"):
            return self._process_items(out["items"], text)
        if out.get("yes_no") == "yes":
            if self.draft and not self.draft.is_empty():
                return self._ask("needs", A("ask_more"))
            return self._needs_prompt(text)
        return [A("close_polite")] + self._end("human_callback_requested")

    def _do_not_call(self, text) -> List[dict]:
        st = self.state
        if self.rid:
            rec = self.tools.set_dnc(st.call_id, self.rid, text[:300])
            self._record("dnc_event", rec)
        return [A("dnc_ack")] + self._end("dnc")

    def _start_complaint(self, out, text) -> List[dict]:
        st = self.state
        if not st.verified:
            return self._reprompt()
        st.open_complaint = True
        st.phase = "COMPLAINT"
        cands = []
        for i in out.get("complaint_items") or []:
            cands += i.get("sku_candidates") or []
        cands = list(dict.fromkeys(cands))
        st.complaint = {"category": complaint.category(text), "text": text[:300], "sku_id": None,
                        "stated": [n for n in (out.get("bare_numbers") or [])]}
        for i in out.get("complaint_items") or []:
            if i.get("quantity") is not None:
                st.complaint["stated"].append(i["quantity"])
        if len(cands) == 1:
            return self._complaint_ask_qty(cands[0])
        return self._ask("complaint_product", A("complaint_ask_product"))

    def _complaint_ask_qty(self, sid) -> List[dict]:
        st = self.state
        st.complaint["sku_id"] = sid
        ctx = complaint.record_context(self.data, self.rid, sid)
        if ctx:
            st.complaint.update({"expected": ctx["qty"], "date": ctx["date"]})
            return self._ask("complaint_qty", A("complaint_ask_quantity", name=ctx["name"], qty=ctx["qty"], unit=ctx["unit"],
                                                date=ctx["date"]))
        return self._ask("complaint_qty", A("complaint_ask_quantity_norecord", name=self._name(sid), unit=self._unit(sid)))

    def _p_complaint_product(self, out, text):
        cands = []
        for i in (out.get("complaint_items") or []) + (out.get("items") or []):
            cands += i.get("sku_candidates") or []
        if not cands:
            res = self.tools.catalog.search(text, self.state.reply_lang)
            cands = [c["sku_id"] for c in res["candidates"]] if res["status"] in ("unique", "ambiguous") else []
        cands = list(dict.fromkeys(cands))
        if len(cands) == 1:
            return self._complaint_ask_qty(cands[0])
        if self.state.pending.asked < 2 and not cands:
            self.state.pending.asked += 1
            return self._reprompt()
        return self._record_complaint(None)

    def _p_complaint_qty(self, out, text):
        nums = list(out.get("bare_numbers") or [])
        for i in (out.get("complaint_items") or []) + (out.get("items") or []):
            if i.get("quantity") is not None:
                nums.append(i["quantity"])
        received = int(nums[-1]) if nums else None
        return self._record_complaint(received, text)

    def _record_complaint(self, received: Optional[int], text: str = "") -> List[dict]:
        st = self.state
        c = st.complaint
        rec = self.tools.log_complaint(st.call_id, self.rid, c.get("category", "other"),
                                       (c.get("text", "") + (" | " + text if text else ""))[:500],
                                       sku_id=c.get("sku_id"), expected_qty_from_record=c.get("expected"),
                                       order_date_from_record=c.get("date"), received_qty_stated=received)
        self._record("complaint", rec)
        self._record("escalation", self.tools.escalate(st.call_id, self.rid, "complaint", "high",
                                                       f"complaint {rec['complaint_id']}",
                                                       {"complaint_id": rec["complaint_id"]}))
        st.phase = "ORDER_COLLECTION"
        return self._ask("complaint_continue", A("complaint_recorded"))

    def _p_complaint_continue(self, out, text):
        st = self.state
        I = set(out.get("intents") or [])
        if out.get("items"):
            return self._process_items(out["items"], text)
        if out.get("yes_no") == "yes" or "affirm" in I:
            if not self.draft.is_empty():
                return self._ask("needs", A("ask_more"))
            return self._needs_prompt(text)
        if not self.draft.is_empty() and (out.get("yes_no") == "no" or "done_ordering" in I):
            return self._done_ordering()
        return [A("close_polite")] + self._end("complaint_logged")

    def _low_confidence(self, why: str) -> List[dict]:
        st = self.state
        st.low_conf_total += 1
        slot = st.pending.kind if st.pending else None
        if self._lc_slot == slot:
            st.low_conf_consecutive += 1
        else:
            st.low_conf_consecutive, self._lc_slot = 1, slot
        if escalation.low_confidence_should_escalate(st.low_conf_consecutive, st.low_conf_total) and \
                "lowconf_escalated" not in st.flags and st.verified:
            st.flags.append("lowconf_escalated")
            self._record("escalation", self.tools.escalate(st.call_id, self.rid, "low_confidence", "medium",
                                                           f"{st.low_conf_total} unclear turns ({why})"))
            prev = st.pending
            st.pending = Pending("lowconf_callback", {"prev": prev, "question": A("low_conf_handoff")})
            return [A("low_conf_handoff")]
        if st.low_conf_total >= 5:
            return [A("close_polite")] + self._end("unclear_line")
        return [A("repeat_request")]
