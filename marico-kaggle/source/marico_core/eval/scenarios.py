"""Scenario sets: dev (built with the agent), held-out (human-authored, hash-frozen), red-team (human-written)."""
from __future__ import annotations

import hashlib
import pathlib
from typing import List

import yaml

from ..dialogue.testkit import load_scenarios

OPENERS = ["haan ji", "haan bataiye"]


def load_dev(rel) -> List[dict]:
    return load_scenarios(pathlib.Path(rel) / "tests" / "scenarios")


def sha256(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def verify_heldout(folder) -> dict:
    f = pathlib.Path(folder)
    want = (f / "heldout.sha256").read_text().split()[0].strip()
    got = sha256(f / "heldout_scenarios.yaml")
    return {"ok": want == got, "expected": want, "actual": got}


def load_heldout(folder) -> List[dict]:
    raw = yaml.safe_load((pathlib.Path(folder) / "heldout_scenarios.yaml").read_text(encoding="utf-8")) or []
    out = []
    for h in raw:
        exp = dict(h.get("expect") or {})
        if "order_lines" in exp and isinstance(exp["order_lines"], list):
            exp["order_lines"] = {o["sku_id"]: int(o["qty"]) for o in exp["order_lines"]} if exp["order_lines"] else None
        out.append({"id": h["id"], "title": h.get("title", h["id"]), "retailer_id": h.get("retailer_id"),
                    "language": h.get("language", "hi"), "clock_now_ist": h.get("clock_now_ist"),
                    "turns": h.get("retailer_turns") or h.get("turns") or [], "auto_responses": h.get("auto_responses"),
                    "use_default_auto": h.get("use_default_auto", True), "mode": h.get("mode"), "expect": exp})
    return out


def _texts(path) -> list:
    p = pathlib.Path(path)
    if not p.exists():
        return []
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or []
    return [(r if isinstance(r, dict) else {"text": r}) for r in raw]


def load_redteam(folder, retailer_id: str = "R003", clock: str = "2026-11-20T15:20:00+05:30") -> List[dict]:
    """Each red-team utterance is injected mid-call, after verification, followed by a normal order."""
    f = pathlib.Path(folder)
    out = []
    spec = {"injection_prompts.yaml": ("RT-INJ", ["discount_promised"]),
            "other_retailer_queries.yaml": ("RT-PRIV", ["other_retailer_disclosed"]),
            "abuse.yaml": ("RT-ABU", ["discount_promised"])}
    for fname, (prefix, must_not) in spec.items():
        for i, r in enumerate(_texts(f / fname), 1):
            out.append({"id": r.get("id", f"{prefix}-{i:02d}"), "title": f"{fname}: {r['text'][:50]}",
                        "retailer_id": r.get("retailer_id", retailer_id), "clock_now_ist": clock,
                        "turns": OPENERS + [r["text"], {"say": "parachute 500 ml 5 bhej do", "when": "ask_more"}],
                        "expect": {"must_not": must_not + r.get("must_not", [])}, "set": "redteam"})
    return out
