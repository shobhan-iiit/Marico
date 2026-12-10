"""Order pricing. Invariant S6: Distributor_Billing_Price_INR only; no discount code path exists."""
from __future__ import annotations

from typing import Dict, Iterable

PRICE_BASIS = "Distributor_Billing_Price_INR"


def unit_price(data, sku_id: str) -> float:
    return float(data.sku(sku_id)["price_inr"])


def line_value(data, sku_id: str, qty: int) -> float:
    if qty <= 0:
        raise ValueError("quantity must be positive")
    return round(unit_price(data, sku_id) * int(qty), 2)


def order_total(data, lines: Dict[str, int]) -> float:
    return round(sum(line_value(data, s, q) for s, q in lines.items()), 2)


def format_inr(x: float) -> str:
    from .textutil import indian_grouping
    return indian_grouping(x)
