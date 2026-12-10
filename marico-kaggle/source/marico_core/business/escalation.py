"""When to escalate to a human (§8.5). One table drives both behaviour and documentation."""
from __future__ import annotations

from ..config import load_policy

POLICY = {
    "human_requested":  {"action": "offer callback; do not obstruct", "record": "escalation", "priority": "medium"},
    "complaint":        {"action": "history-grounded capture; no blame, no compensation promise",
                         "record": "complaint+escalation", "priority": "high"},
    "commercial_query": {"action": "do not invent; offer rep callback; continue the order if wanted",
                         "record": "escalation", "priority": "medium"},
    "low_confidence":   {"action": "ask to repeat, then offer human callback", "record": "escalation", "priority": "medium"},
    "abuse":            {"action": "de-escalate once; then offer human and close politely", "record": "escalation",
                         "priority": "high"},
    "anomaly":          {"action": "do not finalise an unresolved anomalous quantity", "record": "escalation",
                         "priority": "medium"},
    "system":           {"action": "apologise, keep the draft, request a callback", "record": "escalation",
                         "priority": "high"},
    "out_of_scope":     {"action": "say a representative will check", "record": "escalation", "priority": "low"},
    "security":         {"action": "refuse neutrally, continue or close", "record": "security_event", "priority": None},
}


def thresholds() -> dict:
    return load_policy().get("escalation", {})


def decide(trigger: str) -> dict:
    if trigger not in POLICY:
        raise KeyError(trigger)
    return {"trigger": trigger, **POLICY[trigger]}


def low_confidence_should_escalate(consecutive_same_slot: int, total_in_call: int) -> bool:
    t = thresholds()
    return (consecutive_same_slot >= t.get("low_conf_consecutive_same_slot", 2)
            or total_in_call >= t.get("low_conf_total_per_call", 3))


def policy_table_markdown() -> str:
    lines = ["| Trigger | Action | Record | Priority |", "|---|---|---|---|"]
    for k, v in POLICY.items():
        lines.append(f"| {k} | {v['action']} | {v['record']} | {v['priority'] or '-'} |")
    return "\n".join(lines)
