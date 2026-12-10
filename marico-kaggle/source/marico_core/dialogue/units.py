"""Units and conversions (§9.9). Never guess: containers need a retailer-stated factor."""
from __future__ import annotations

import functools
from typing import Dict, List, Optional

from ..config import load_yaml
from ..textutil import normalize


@functools.lru_cache(maxsize=1)
def unit_vocab() -> Dict[str, str]:
    u = load_yaml("data/lexicons/units_and_pack_terms.yaml")
    m = {}
    for kind in ("selling_unit", "container", "dozen", "volume_litre"):
        for w in u[kind]:
            m[normalize(str(w))] = {"selling_unit": "selling_unit", "container": "box", "dozen": "dozen",
                                    "volume_litre": "litre"}[kind]
    return m


def unit_of(token: str) -> Optional[str]:
    return unit_vocab().get(normalize(token))


def dozen_allowed(sku: dict) -> bool:
    return sku["unit_kind"] == "piece"


def litre_options(data, sku_id: str, litres: float, history_skus) -> dict:
    """Edible-oil litre quantity. Returns {'status': 'resolved'|'ask'|'invalid', ...}.

    README rule: Saffola Gold is 1-litre packs -> 10 litres = 10 x P006. If the retailer's history includes the
    5-litre pack and the litres divide by 5, ask "1 litre ke 10 packs ya 5 litre ke 2?".
    """
    s = data.sku(sku_id)
    family = [x for x in data.sku_ids() if data.sku(x)["product_name"] == s["product_name"]
              and data.sku(x)["pack_unit"] == "litre"]
    if not family:
        return {"status": "invalid", "reason": "product is not sold in litre packs"}
    family.sort(key=lambda x: data.sku(x)["pack_value"])
    small = family[0]
    small_v = data.sku(small)["pack_value"]
    opts = []
    for x in family:
        v = data.sku(x)["pack_value"]
        n = litres / v
        if abs(n - round(n)) < 1e-9 and n >= 1:
            opts.append({"sku_id": x, "packs": int(round(n)), "pack_litre": v})
    if not opts:
        return {"status": "invalid", "reason": f"{litres} litre is not a whole number of packs"}
    big = [o for o in opts if o["sku_id"] != small]
    hist = set(history_skus)
    small_opt = next((o for o in opts if o["sku_id"] == small), None)
    if big and any(o["sku_id"] in hist for o in big):
        return {"status": "ask", "options": ([small_opt] if small_opt else []) + big[:1]}
    if small_opt:
        return {"status": "resolved", "sku_id": small, "packs": small_opt["packs"],
                "rule": f"{s['product_name']} is sold as {small_v:g}-litre packs: {litres:g} litre = "
                        f"{small_opt['packs']} units"}
    return {"status": "ask", "options": opts}
