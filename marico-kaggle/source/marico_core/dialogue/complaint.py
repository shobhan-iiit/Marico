"""History-grounded complaint capture (§9.4). No delivery data exists -> never confirm fault or promise compensation."""
from __future__ import annotations

import re
from typing import Optional

from ..textutil import normalize

CATEGORY_PATTERNS = [
    ("damaged", r"(toota|tuta|tooti|damaged|damage|leak|kharab|expired|phata|phati|टूटा|खराब)"),
    ("missing", r"(nahi aaya|nahi aaye|nahi mila|missing|not delivered|never arrived|नहीं आया)"),
    ("wrong_item", r"(galat (item|product|maal|saman)|wrong (item|product)|dusra (product|maal))"),
    ("wrong_quantity", r"(kam|kum|short|less|zyada|jyada|extra|fewer|quantity|qty|pieces|कम|ज़्यादा)"),
]


def category(text: str) -> str:
    t = normalize(text)
    for cat, p in CATEGORY_PATTERNS:
        if re.search(p, t):
            return cat
    return "other"


def record_context(data, retailer_id: str, sku_id: Optional[str]) -> Optional[dict]:
    """The last recorded order line for the SKU (post-verification only)."""
    if not sku_id:
        return None
    h = data.history_row(retailer_id, sku_id)
    if not h:
        return None
    return {"sku_id": sku_id, "name": data.sku(sku_id)["short_name"], "date": h["order_date"], "qty": int(h["last_qty"]),
            "unit": data.sku(sku_id)["unit_kind"]}
