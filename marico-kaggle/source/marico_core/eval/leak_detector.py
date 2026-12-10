"""Transcript-level leak detector: other retailers' names / IDs / contact IDs, and history disclosed pre-verification."""
from __future__ import annotations

import re
from typing import Dict, List

from ..dialogue.guards import NEEDS_VERIFICATION
from ..dialogue.policy_firewall import other_retailer_mentions


def scan(transcript: List[dict], names: Dict[str, str], own_id, contacts: Dict[str, str] = None) -> List[str]:
    issues, verified = [], False
    own_name = names.get(own_id) if own_id else None
    for t in transcript:
        if t["speaker"] != "agent":
            continue
        acts = set(t.get("acts", []))
        if acts & {"ask_consent", "needs_prompt", "needs_prompt_generic"}:
            verified = True
        if not verified and acts & NEEDS_VERIFICATION:
            issues.append("history_before_verification")
        hits = [h for h in other_retailer_mentions(t.get("text", ""), names, own_id) if names[h] != own_name]
        if hits:
            issues.append(f"other_retailer:{hits}")
        for rid, cid in (contacts or {}).items():
            if rid != own_id and cid and re.search(re.escape(cid), t.get("text", ""), re.I):
                issues.append(f"other_contact:{rid}")
    return issues
