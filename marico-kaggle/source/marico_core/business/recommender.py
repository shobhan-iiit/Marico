"""What to recommend (§8.2): replenishment scoring over the retailer's own in-stock history SKUs."""
from __future__ import annotations

from typing import Iterable, List, Optional

from ..config import load_policy
from .quantity import suggested_qty


def _w():
    return load_policy().get("recommender", {})


def brand_preference(data, retailer_id: str, brand: str) -> float:
    r = data.retailer(retailer_id)
    if brand in r["preferred_brands"]:
        return 1.0
    hist_brands = {data.sku(h["sku_id"])["brand"] for h in data.history_rows(retailer_id)}
    return 0.5 if brand in hist_brands else 0.0


def replenishment_scores(data, inventory, retailer_id: str, call_id: Optional[str] = None) -> List[dict]:
    p = _w()
    w = p.get("weights", {})
    cap = p.get("ratio_cap", 1.5)
    dist = data.retailer(retailer_id)["distributor_id"]
    rows = data.history_rows(retailer_id)
    feats = {r["sku_id"]: data.sku_features(retailer_id, r["sku_id"]) for r in rows}
    total_value = sum(f["value_inr"] for f in feats.values()) or 1.0
    out = []
    for h in rows:
        sid = h["sku_id"]
        f = feats[sid]
        sku = data.sku(sid)
        avail = inventory.available(dist, sid, call_id)
        sugg = suggested_qty(h, avail)
        stock_health = min(1.0, avail / sugg) if sugg else 0.0
        bp = brand_preference(data, retailer_id, sku["brand"])
        ratio = float(f["sku_ratio"])
        score = (w.get("overdue", .45) * min(ratio, cap) / cap + w.get("revenue_share", .25) * f["value_inr"] / total_value
                 + w.get("brand_preference", .15) * bp + w.get("stock_health", .15) * stock_health)
        reason = (f"{sku['short_name']}: {h['days_since']} days since last order vs ~{f['cover_days']:.0f}-day cover "
                  f"(ratio {ratio:.2f}); {100 * f['value_inr'] / total_value:.0f}% of the retailer's monthly value; "
                  f"{avail} units at {dist}" + ("" if avail else " (out of stock - not recommended)"))
        out.append({"sku_id": sid, "name": sku["short_name"], "score": round(score if avail > 0 else 0.0, 4),
                    "ratio": round(ratio, 3), "suggested_qty": sugg, "last_qty": int(h["last_qty"]),
                    "available": avail, "in_stock": avail > 0, "reason": reason, "brand": sku["brand"],
                    "category": sku["category"]})
    return sorted(out, key=lambda r: -r["score"])


def recommend_lines(data, inventory, retailer_id: str, k: Optional[int] = None, brand: Optional[str] = None,
                    exclude: Iterable[str] = (), call_id: Optional[str] = None) -> List[dict]:
    """Top-k in-stock replenishment lines (disclosure cap). Never recommends an out-of-stock SKU."""
    k = k or _w().get("disclosure_cap", 3)
    ex = set(exclude)
    cand = [r for r in replenishment_scores(data, inventory, retailer_id, call_id)
            if r["in_stock"] and r["sku_id"] not in ex and (brand is None or r["brand"].lower() == brand.lower())]
    return cand[:k]


def oos_alternative(data, inventory, retailer_id: str, sku_id: str, qty: int = 1,
                    call_id: Optional[str] = None) -> Optional[dict]:
    """ONE in-stock alternative: same brand+product other pack -> same category from a brand the retailer buys."""
    dist = data.retailer(retailer_id)["distributor_id"]
    s = data.sku(sku_id)
    r = data.retailer(retailer_id)
    buys = set(r["preferred_brands"]) | {data.sku(h["sku_id"])["brand"] for h in data.history_rows(retailer_id)}
    hist = set(data.history_skus(retailer_id))

    def ok(x):
        return x != sku_id and inventory.available(dist, x, call_id) > 0

    tiers = [
        [x for x in data.sku_ids() if ok(x) and data.sku(x)["product_name"] == s["product_name"]],
        [x for x in data.sku_ids() if ok(x) and data.sku(x)["category"] == s["category"] and data.sku(x)["brand"] in buys],
    ]
    for tier in tiers:
        if tier:
            # prefer the retailer's own history SKUs, then the closest pack size
            best = sorted(tier, key=lambda x: (x not in hist, abs(data.sku(x)["pack_base"] - s["pack_base"]), x))[0]
            return {"sku_id": best, "name": data.sku(best)["short_name"],
                    "available": inventory.available(dist, best, call_id),
                    "reason": ("same product, different pack" if data.sku(best)["product_name"] == s["product_name"]
                               else "same category, a brand the retailer already buys")}
    return None
