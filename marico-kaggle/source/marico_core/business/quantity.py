"""How much to recommend (§8.3). A sanity-checked HEURISTIC: the data has no next-order ground truth."""
from __future__ import annotations

import statistics
from typing import Optional

from ..config import load_policy


def _p():
    return load_policy().get("quantity", {})


def suggested_qty(hist: dict, available: int) -> int:
    """round(0.5*last + 0.5*avg), clipped to [1, min(available, 2*max(last, prev, avg))]. 0 if no stock."""
    p = _p()
    if available <= 0:
        return 0
    raw = round(p.get("w_last", 0.5) * hist["last_qty"] + p.get("w_avg", 0.5) * hist["avg_monthly_qty"])
    cap = min(available, int(p.get("cap_multiple_of_max_history", 2) * max(hist["last_qty"], hist["prev_qty"],
                                                                           hist["avg_monthly_qty"])))
    return int(max(1, min(raw, max(1, cap))))


def is_anomalous(qty: int, hist: Optional[dict]) -> bool:
    p = _p()
    if not hist:
        return qty > 3 * p.get("anomaly_min_units", 20)
    mx = max(hist["last_qty"], hist["prev_qty"], hist["avg_monthly_qty"])
    return qty > p.get("anomaly_multiple", 3) * mx and qty > p.get("anomaly_min_units", 20)


def trial_qty(data, retailer_id: str, sku_id: str) -> int:
    """Cross-sell trial quantity: own history if present, else half the median last qty of same-category SKUs, 1..3."""
    h = data.history_row(retailer_id, sku_id)
    if h:
        return int(h["last_qty"])
    cat = data.sku(sku_id)["category"]
    same = [r["last_qty"] for r in data.history_rows(retailer_id) if data.sku(r["sku_id"])["category"] == cat]
    base = statistics.median(same) if same else 2
    return int(max(1, min(_p().get("trial_qty_max", 3), round(0.5 * base))))


def sanity_check(data) -> dict:
    """Consistency check (NOT validation): share of suggestions within +-30% of average monthly qty."""
    n = within = 0
    for r in data.history.to_dict("records"):
        s = round(0.5 * r["last_qty"] + 0.5 * r["avg_monthly_qty"])
        n += 1
        within += abs(s - r["avg_monthly_qty"]) <= 0.3 * r["avg_monthly_qty"]
    return {"n": n, "within_30pct_of_avg": within / n if n else 0.0,
            "note": "consistency check only - no next-order ground truth exists in the data"}
