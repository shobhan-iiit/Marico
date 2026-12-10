"""Business + schema validation of a structured order before hand-off to a distributor OMS."""
from __future__ import annotations

from typing import List

from ..contracts import errors
from ..pricing import PRICE_BASIS


def validate(order: dict, data, inventory=None) -> List[str]:
    errs = [f"schema: {e}" for e in errors(order, "order")]
    if errs:
        return errs
    r = data.retailer(order["retailer_id"])
    if order["distributor_id"] != r["distributor_id"]:
        errs.append("distributor does not match Retailer_Master mapping")
    if r["dnc"]:
        errs.append("retailer is do-not-call")
    if order["confirmation"]["status"] != "CONFIRMED":
        errs.append("not confirmed")
    if order["price_basis"] != PRICE_BASIS:
        errs.append("wrong price basis")
    seen = set()
    total = 0.0
    for l in order["lines"]:
        s = data.sku(l["sku_id"])
        if l["sku_id"] in seen:
            errs.append(f"duplicate line {l['sku_id']} (must be merged)")
        seen.add(l["sku_id"])
        if abs(l["unit_price_inr"] - float(s["price_inr"])) > 1e-6:
            errs.append(f"{l['sku_id']}: unit price != billing price")
        if abs(l["line_value_inr"] - l["quantity_units"] * float(s["price_inr"])) > 0.01:
            errs.append(f"{l['sku_id']}: line value != qty x price (discount?)")
        if l["quantity_units"] < int(s["moq_units"]):
            errs.append(f"{l['sku_id']}: below MOQ")
        snap = data.snapshot_stock(order["distributor_id"], l["sku_id"])
        if l["quantity_units"] > snap:
            errs.append(f"{l['sku_id']}: {l['quantity_units']} > snapshot stock {snap}")
        total += l["line_value_inr"]
    if abs(total - order["order_value_inr"]) > 0.01:
        errs.append("order value != sum of lines")
    return errs
