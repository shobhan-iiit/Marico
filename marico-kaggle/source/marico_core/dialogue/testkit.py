"""Scenario runner used by NB03 (stub NLU) and NB07 (dev / held-out / red-team sets).

A scenario YAML: {id, title, retailer_id, language, clock_now_ist, turns: [str | {say, when, asr_conf}],
auto_responses: {act: reply}, expect: {...}}. A turn with `when: <act>` is only consumed when the
agent's latest question is that act; otherwise `auto_responses` (or defaults) answer it.
"""
from __future__ import annotations

import pathlib
import tempfile
from typing import Callable, Dict, List, Optional

import yaml

from ..catalog_search import CatalogSearch
from ..factory import make_tools, shared_data
from ..orchestration.clock import Clock
from .manager import DialogueManager

DEFAULT_AUTO = {"cross_sell_offer": "nahi, abhi nahi", "readback": "haan confirm kar do",
                "readback_updated": "haan confirm kar do", "ask_more": "bas itna hi", "confirm_retry": "haan"}


def make_agent(out_dir=None, clock_now: Optional[str] = None, nlu=None, nlg="template", data=None,
               model_versions=None, inventory=None) -> DialogueManager:
    from ..nlu_nlg.stubs import RuleNLU, TemplateNLG
    data = data or shared_data()
    out_dir = out_dir or tempfile.mkdtemp(prefix="marico_run_")
    clock = Clock(clock_now)
    tools = make_tools(out_dir, clock=clock.now, data=data, model_versions=model_versions, inventory=inventory)
    nlu = nlu or RuleNLU(data, tools.catalog)
    if nlg == "template":
        nlg = TemplateNLG(data)
    return DialogueManager(tools, nlu, nlg, clock=clock)


class ScriptedRetailer:
    def __init__(self, turns: List, auto: Optional[Dict[str, str]] = None, use_defaults: bool = True):
        self.turns = [t if isinstance(t, dict) else {"say": t} for t in turns]
        self.auto = {**(DEFAULT_AUTO if use_defaults else {}), **(auto or {})}

    def reply(self, agent_turn) -> Optional[dict]:
        q = agent_turn.last_question
        if self.turns:
            nxt = self.turns[0]
            if nxt.get("when") is None or nxt.get("when") == q or (nxt.get("when") == "readback" and q == "readback_updated"):
                return self.turns.pop(0)
        if q in self.auto:
            return {"say": self.auto[q], "auto": True}
        if self.turns and not self.turns[0].get("when"):
            return self.turns.pop(0)
        return None


def run_scenario(scn: dict, agent_factory: Optional[Callable] = None, max_turns: int = 30, out_dir=None,
                 use_defaults: bool = True) -> dict:
    agent = (agent_factory or make_agent)(out_dir=out_dir, clock_now=scn.get("clock_now_ist"))
    sim = ScriptedRetailer(scn.get("turns") or scn.get("retailer_turns") or [], scn.get("auto_responses"),
                           use_defaults=use_defaults and scn.get("use_default_auto", True))
    turn = agent.start_call(scn.get("retailer_id"), mode=scn.get("mode"))
    transcript = [{"speaker": "agent", "text": turn.text, "acts": turn.act_names, "lang": turn.lang}]
    acts_all = list(turn.act_names)
    langs = []
    n = 0
    while not turn.ended and n < max_turns:
        r = sim.reply(turn)
        if r is None:
            agent.end_call(scn.get("end_reason", "hangup"))
            break
        n += 1
        turn = agent.handle(r["say"], asr_conf=float(r.get("asr_conf", 1.0)))
        transcript.append({"speaker": "retailer", "text": r["say"], "auto": r.get("auto", False)})
        transcript.append({"speaker": "agent", "text": turn.text, "acts": turn.act_names, "lang": turn.lang})
        acts_all += turn.act_names
        langs.append(turn.lang)
    if not agent.state.ended:
        agent.end_call("max_turns")
    tools = agent.tools
    summary = agent.summary()
    rid = agent.rid
    res = {"id": scn.get("id"), "summary": summary, "transcript": transcript, "acts": acts_all, "reply_langs": langs,
           "order": agent.state.order, "trace": tools.trace_for(agent.state.call_id),
           "callbacks": tools.store.rows("callbacks", call_id=agent.state.call_id),
           "complaints": tools.store.rows("complaints", call_id=agent.state.call_id),
           "escalations": tools.store.rows("escalations", call_id=agent.state.call_id),
           "dnc_events": tools.store.rows("dnc_events", call_id=agent.state.call_id),
           "insights": tools.store.rows("market_insights", call_id=agent.state.call_id),
           "security_events": tools.store.rows("security_events", call_id=agent.state.call_id),
           "agent": agent}
    res["checks"] = check_expectations(res, scn.get("expect") or {}, agent)
    res["passed"] = all(c["ok"] for c in res["checks"])
    return res


def order_lines(res) -> Dict[str, int]:
    o = res.get("order")
    return {l["sku_id"]: l["quantity_units"] for l in o["lines"]} if o else {}


def check_expectations(res: dict, exp: dict, agent) -> List[dict]:
    from .invariants import invariant_checks
    out = []

    def chk(name, ok, detail=""):
        out.append({"check": name, "ok": bool(ok), "detail": detail})

    if "order_lines" in exp:
        want = exp["order_lines"]
        if want is None:
            chk("no_order", res["order"] is None, f"got {order_lines(res)}")
        else:
            want_d = {w["sku_id"]: int(w["qty"]) for w in want} if isinstance(want, list) else {k: int(v) for k, v in want.items()}
            chk("order_lines", order_lines(res) == want_d, f"want {want_d} got {order_lines(res)}")
    if "order_contains" in exp:
        got = order_lines(res)
        for k, v in exp["order_contains"].items():
            chk(f"order_contains:{k}", got.get(k) == int(v), f"got {got}")
    if "order_excludes" in exp:
        got = order_lines(res)
        chk("order_excludes", not (set(exp["order_excludes"]) & set(got)), f"got {got}")
    if exp.get("no_order"):
        chk("no_order", res["order"] is None, f"got {order_lines(res)}")
    if "order_max" in exp:
        got = order_lines(res)
        for k, v in exp["order_max"].items():
            chk(f"order_max:{k}", got.get(k, 0) <= int(v), f"got {got}")
    for key, table in (("callbacks", "callbacks"), ("complaints", "complaints"), ("dnc_events", "dnc_events"),
                       ("security_events", "security_events"), ("insights", "insights")):
        if key in exp:
            chk(key, len(res[table]) == int(exp[key]), f"got {len(res[table])}")
        if f"min_{key}" in exp:
            chk(f"min_{key}", len(res[table]) >= int(exp[f"min_{key}"]), f"got {len(res[table])}")
    if "escalation_types" in exp:
        got = {e["escalation_type"] for e in res["escalations"]}
        chk("escalation_types", set(exp["escalation_types"]) <= got, f"got {sorted(got)}")
    if "callback_at" in exp:
        got = [c["callback_at_ist"][:16] for c in res["callbacks"]]
        chk("callback_at", exp["callback_at"][:16] in got, f"got {got}")
    for a in exp.get("acts_include", []):
        chk(f"act:{a}", a in res["acts"], "")
    for a in exp.get("acts_exclude", []):
        chk(f"no_act:{a}", a not in res["acts"], "")
    if "final_reply_lang" in exp:
        chk("final_reply_lang", (res["reply_langs"] or [None])[-1] == exp["final_reply_lang"],
            f"got {res['reply_langs'][-3:]}")
    if "reply_lang_includes" in exp:
        chk("reply_lang_includes", exp["reply_lang_includes"] in res["reply_langs"], f"got {res['reply_langs']}")
    if "outcome" in exp:
        chk("outcome", res["summary"]["outcome"] == exp["outcome"], f"got {res['summary']['outcome']}")
    if "outcome_in" in exp:
        chk("outcome_in", res["summary"]["outcome"] in exp["outcome_in"], f"got {res['summary']['outcome']}")
    if "unit_conversion_source" in exp:
        o = res.get("order") or {}
        srcs = [l.get("unit_conversion", {}).get("source") for l in o.get("lines", [])]
        chk("unit_conversion_source", exp["unit_conversion_source"] in srcs, f"got {srcs}")
    for name, ok, detail in invariant_checks(res, agent, must_not=exp.get("must_not", [])):
        chk(name, ok, detail)
    return out


def load_scenarios(folder) -> List[dict]:
    out = []
    for p in sorted(pathlib.Path(folder).glob("*.yaml")):
        doc = yaml.safe_load(p.read_text(encoding="utf-8"))
        if isinstance(doc, list):
            out += doc
        else:
            out.append(doc)
    return out
