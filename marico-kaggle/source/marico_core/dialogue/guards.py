"""Guards enforced before any act is emitted (safety net under the dialogue logic)."""
from __future__ import annotations

from typing import List

# acts whose slots may contain purchase history / order data -> only after verification
NEEDS_VERIFICATION = {"needs_prompt", "complaint_ask_quantity", "cross_sell_offer", "readback", "readback_updated",
                      "line_added", "line_updated", "ask_quantity", "ask_quantity_vague", "stock_shortfall",
                      "order_placed", "anomaly_confirm"}


class GuardViolation(Exception):
    pass


def check_disclosure(acts: List[dict], verified: bool) -> List[dict]:
    """Drop history-bearing acts before verification (privacy, CS15) - replaced by a re-verification."""
    if verified:
        return acts
    safe = [a for a in acts if a["act"] not in NEEDS_VERIFICATION]
    if len(safe) != len(acts):
        safe.append({"act": "verify_repeat", "slots": {}, "guard": "pre_verification_disclosure_blocked"})
    return safe


def check_stock(draft, tools, call_id: str, retailer_id: str) -> List[str]:
    """S1: per-SKU draft quantity must not exceed what this call may take."""
    bad = []
    for sku, qty in draft.as_dict().items():
        if qty > tools.inv.available(tools._dist(retailer_id), sku, call_id):
            bad.append(sku)
    return bad


def check_confirmation(readback_version, draft_version) -> bool:
    """S4: only a 'yes' after the read-back of the CURRENT version may finalise."""
    return readback_version is not None and readback_version == draft_version
