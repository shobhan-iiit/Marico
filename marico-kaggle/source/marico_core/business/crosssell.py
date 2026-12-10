"""When and what to cross-sell (§8.4). No peer-lift / cross-retailer inference (unsupported by the data).

Types: A pack trade-up | B history gap (own history SKU, other category, overdue) |
C adjacent category (oats <-> masala oats, personal care) | D expansion (never bought, preferred brand).
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

from ..config import load_policy
from .quantity import trial_qty
from .recommender import brand_preference


def _p():
    return load_policy().get("cross_sell", {})


def _label(data, retailer_id):
    lm = _p().get("label_map", {})
    return lm.get(data.retailer(retailer_id)["cross_sell_label"], {"type": None, "skus": []})


def candidates(data, inventory, retailer_id: str, order_skus: Iterable[str] = (),
               call_id: Optional[str] = None) -> List[dict]:
    p = _p()
    w = p.get("weights", {})
    dist = data.retailer(retailer_id)["distributor_id"]
    hist = {h["sku_id"]: h for h in data.history_rows(retailer_id)}
    order = set(order_skus)
    order_cats = {data.sku(s)["category"] for s in order}
    label = _label(data, retailer_id)
    prefs = set(data.retailer(retailer_id)["preferred_brands"])
    out: Dict[str, dict] = {}

    def avail(s):
        return inventory.available(dist, s, call_id)

    def add(sku, typ, evidence, reason, related=None):
        if sku in order or avail(sku) <= 0:
            return
        tq = trial_qty(data, retailer_id, sku)
        tq = min(tq, avail(sku))
        if tq <= 0:
            return
        label_match = 1.0 if (label.get("type") == typ or sku in label.get("skus", [])) else 0.0
        stock_health = min(1.0, avail(sku) / max(1, tq))
        bp = brand_preference(data, retailer_id, data.sku(sku)["brand"])
        score = (w.get("evidence", .35) * evidence + w.get("brand_pref", .25) * bp + w.get("label_match", .2) * label_match
                 + w.get("stock_health", .2) * stock_health)
        c = {"sku_id": sku, "name": data.sku(sku)["short_name"], "type": typ, "score": round(score, 4),
             "evidence": round(evidence, 3), "label_match": label_match, "trial_qty": int(tq), "reason": reason,
             "related_sku": related, "last_qty": int(hist[sku]["last_qty"]) if sku in hist else None,
             "available": avail(sku)}
        if sku not in out or out[sku]["score"] < c["score"]:
            out[sku] = c

    # B - history gap: own history SKU in a category not already on the order, overdue
    for s, h in hist.items():
        f = data.sku_features(retailer_id, s)
        if data.sku(s)["category"] in order_cats:
            continue
        if f["sku_ratio"] >= load_policy().get("call_planner", {}).get("overdue_ratio", 0.8):
            add(s, "B", min(f["sku_ratio"], 1.5) / 1.5,
                f"{data.sku(s)['short_name']} is in this retailer's own history and is due "
                f"({h['days_since']} days since last order, ratio {f['sku_ratio']:.2f})")
    # A - pack trade-up
    for small, large in p.get("trade_up_pairs", []):
        if small in hist and large not in hist:
            vol = min(1.0, hist[small]["avg_monthly_qty"] / 20.0)
            add(large, "A", vol, f"buys {data.sku(small)['short_name']} but never {data.sku(large)['short_name']}",
                related=small)
    # C - adjacent categories
    adj = p.get("adjacent", {})
    for key, rule in adj.items():
        have_any = rule.get("have_any")
        if have_any:
            have = [s for s in have_any if s in hist]
            if not have or any(o in hist for o in rule["offer"]):
                continue
            vol = min(1.0, sum(hist[s]["avg_monthly_qty"] for s in have) / 20.0)
            for o in rule["offer"]:
                add(o, "C", vol, f"buys {', '.join(data.sku(s)['short_name'] for s in have)}; "
                                 f"{data.sku(o)['short_name']} is the adjacent product", related=have[0])
        else:
            pc_hist = [s for s in hist if data.sku(s)["category"] == "Personal care"]
            vol = min(1.0, sum(hist[s]["avg_monthly_qty"] for s in pc_hist) / 20.0) if pc_hist else 0.1
            for o in rule["offer"]:
                if o not in hist:
                    add(o, "C", vol, f"personal-care range: {data.sku(o)['short_name']} never bought here",
                        related=pc_hist[0] if pc_hist else None)
    # D - expansion: never bought, preferred brand
    for s in data.sku_ids():
        if s not in hist and data.sku(s)["brand"] in prefs:
            add(s, "D", p.get("expansion_evidence", 0.2),
                f"{data.sku(s)['short_name']}: never bought, {data.sku(s)['brand']} is a preferred brand")
    prio = {t: i for i, t in enumerate(p.get("type_priority", ["B", "A", "C", "D"]))}
    return sorted(out.values(), key=lambda c: (-c["score"], prio.get(c["type"], 9), c["sku_id"]))


def gate(state_flags: dict) -> (bool, str):
    """Cross-sell gate (all must hold). state_flags from the dialogue manager."""
    checks = [
        (state_flags.get("confirmed_core_lines", 0) >= 1, "no retailer-confirmed core line yet"),
        (not state_flags.get("open_complaint"), "open complaint in this call"),
        (not state_flags.get("refusal"), "retailer refused / not interested"),
        (state_flags.get("sentiment", "neutral") not in ("negative", "angry"), "negative sentiment"),
        (not state_flags.get("offered_already"), "already offered once in this call"),
        (not state_flags.get("rushing"), "retailer is rushing / busy"),
    ]
    for ok, why in checks:
        if not ok:
            return False, why
    return True, "gate passed"


def select(data, inventory, retailer_id: str, order_skus: Iterable[str], state_flags: dict,
           call_id: Optional[str] = None) -> Optional[dict]:
    ok, why = gate(state_flags)
    if not ok:
        return None
    th = _p().get("threshold", 0.45)
    for c in candidates(data, inventory, retailer_id, order_skus, call_id):
        if c["score"] >= th:
            return c
    return None


def eligibility_counts(data, inventory, exclude_dnc: bool = False) -> dict:
    """Retailers eligible per type (in stock at the mapped distributor) - reproduces the plan's §3.1 table."""
    out = {"A_parachute_200_to_500": 0, "A_any_pair": 0, "B_gold_in_history": 0, "B_gold_in_history_in_stock": 0,
           "C_oats_masala": 0, "C_personal_care": 0, "D_expansion_ge1": 0, "D_avg_candidates": 0.0}
    d_counts = []
    for rid in data.retailer_ids():
        r = data.retailer(rid)
        if exclude_dnc and r["dnc"]:
            continue
        dist = r["distributor_id"]
        hist = set(data.history_skus(rid))
        st = lambda s: inventory.snapshot(dist, s) > 0  # noqa: E731
        if "P002" in hist and "P001" not in hist and st("P001"):
            out["A_parachute_200_to_500"] += 1
        if any(a in hist and b not in hist and st(b) for a, b in _p().get("trade_up_pairs", [])):
            out["A_any_pair"] += 1
        gold = hist & {"P006", "P007"}
        if gold:
            out["B_gold_in_history"] += 1
            if any(st(g) for g in gold):
                out["B_gold_in_history_in_stock"] += 1
        oats = hist & {"P009", "P010"}
        if (oats and "P011" not in hist and st("P011")) or ("P011" in hist and not oats and (st("P009") or st("P010"))):
            out["C_oats_masala"] += 1
        if any(s not in hist and st(s) for s in ("P012", "P013", "P014", "P015")):
            out["C_personal_care"] += 1
        prefs = set(r["preferred_brands"])
        n = sum(1 for s in data.sku_ids() if s not in hist and st(s) and data.sku(s)["brand"] in prefs)
        d_counts.append(n)
        out["D_expansion_ge1"] += n >= 1
    out["D_avg_candidates"] = round(sum(d_counts) / max(1, len(d_counts)), 2)
    return out
