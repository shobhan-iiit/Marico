"""Business impact model (Deliverable D). Data-grounded whitespace + explicit scenario assumptions."""
from __future__ import annotations

from typing import Dict

import pandas as pd

SCENARIOS = {
    "conservative": {"connect_rate": 0.50, "conversion": 0.35, "cross_sell_accept": 0.10, "human_fallback": 0.25,
                     "cost_per_call_min_inr": 2.0, "compute_per_call_inr": 1.5},
    "base":         {"connect_rate": 0.60, "conversion": 0.45, "cross_sell_accept": 0.18, "human_fallback": 0.15,
                     "cost_per_call_min_inr": 1.5, "compute_per_call_inr": 1.0},
    "aggressive":   {"connect_rate": 0.70, "conversion": 0.55, "cross_sell_accept": 0.25, "human_fallback": 0.08,
                     "cost_per_call_min_inr": 1.0, "compute_per_call_inr": 0.6},
}
HUMAN_BASELINE = {"calls_per_day": 80, "conversion": 0.40, "cost_per_day_inr": 1200, "talk_min": 4.0}   # assumptions


def whitespace(data, inventory) -> Dict:
    """In-stock never-bought SKUs of preferred brands and overdue value per retailer (callable retailers only)."""
    rows = []
    for rid in data.retailer_ids():
        r = data.retailer(rid)
        if r["dnc"]:
            continue
        hist = set(data.history_skus(rid))
        dist = r["distributor_id"]
        cands = [s for s in data.sku_ids() if s not in hist and inventory.snapshot(dist, s) > 0
                 and data.sku(s)["brand"] in r["preferred_brands"]]
        f = data.retailer_features(rid)
        rows.append({"retailer_id": rid, "whitespace_skus": len(cands),
                     "whitespace_value_trial_inr": sum(2 * float(data.sku(s)["price_inr"]) for s in cands),
                     "overdue_value_month_inr": f["monthly_value_inr"] * f["actionable_share"],
                     "skus_bought": len(hist)})
    df = pd.DataFrame(rows)
    return {"table": df, "avg_whitespace_skus": round(df.whitespace_skus.mean(), 2),
            "penetration_now": round(df.skus_bought.mean() / len(data.sku_ids()), 3),
            "overdue_value_total_inr": round(df.overdue_value_month_inr.sum()),
            "whitespace_trial_value_total_inr": round(df.whitespace_value_trial_inr.sum())}


def scenario_sheet(data, inventory, outlets_per_day: int = 500_000, aov_inr: float = None) -> pd.DataFrame:
    ws = whitespace(data, inventory)
    if aov_inr is None:
        aov_inr = float(data.prefs.typical_order_value_inr.mean())
    trial_val = ws["whitespace_trial_value_total_inr"] / max(1, len(ws["table"])) / max(1, ws["avg_whitespace_skus"])
    rows = []
    for name, s in SCENARIOS.items():
        connected = outlets_per_day * s["connect_rate"]
        orders = connected * s["conversion"]
        cs_orders = orders * s["cross_sell_accept"]
        aov = aov_inr + trial_val * s["cross_sell_accept"]
        cost = connected * 3.0 * s["cost_per_call_min_inr"] + outlets_per_day * s["compute_per_call_inr"] + \
            connected * s["human_fallback"] * HUMAN_BASELINE["cost_per_day_inr"] / HUMAN_BASELINE["calls_per_day"]
        human_cost_per_order = HUMAN_BASELINE["cost_per_day_inr"] / (HUMAN_BASELINE["calls_per_day"] * HUMAN_BASELINE["conversion"])
        rows.append({"scenario": name, **s, "connected_calls": round(connected), "orders": round(orders),
                     "cross_sell_lines": round(cs_orders), "aov_inr": round(aov), "aov_uplift_pct": round(100 * (aov / aov_inr - 1), 1),
                     "gmv_inr": round(orders * aov), "cost_inr": round(cost), "cost_per_order_inr": round(cost / orders, 1),
                     "human_cost_per_order_inr": round(human_cost_per_order, 1),
                     "penetration_uplift_pp": round(100 * s["cross_sell_accept"] * s["conversion"] / len(data.sku_ids()), 2),
                     "human_hours_freed": round(connected * (1 - s["human_fallback"]) * HUMAN_BASELINE["talk_min"] / 60)})
    return pd.DataFrame(rows)


def sensitivity(data, inventory) -> pd.DataFrame:
    base = SCENARIOS["base"]
    out = []
    for k in ("connect_rate", "conversion", "cross_sell_accept", "human_fallback", "cost_per_call_min_inr"):
        for f in (0.8, 1.2):
            SCENARIOS["_tmp"] = {**base, k: base[k] * f}
            df = scenario_sheet(data, inventory)
            r = df[df.scenario == "_tmp"].iloc[0]
            out.append({"parameter": k, "factor": f, "cost_per_order_inr": r.cost_per_order_inr, "gmv_inr": r.gmv_inr})
            del SCENARIOS["_tmp"]
    return pd.DataFrame(out)
