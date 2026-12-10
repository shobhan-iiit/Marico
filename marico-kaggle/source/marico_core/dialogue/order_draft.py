"""Versioned order draft (invariant S4: any change bumps `version`; only the latest read-back can confirm)."""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional

from ..models import DraftLine, DraftOrder, UnitConversion


class OrderDraft:
    def __init__(self, call_id: str, retailer_id: str):
        self.call_id = call_id
        self.retailer_id = retailer_id
        self.version = 0
        self.lines: "OrderedDict[str, dict]" = OrderedDict()
        self.history: List[dict] = []

    def _bump(self, op: str, sku: str, qty: Optional[int]) -> None:
        self.version += 1
        self.history.append({"version": self.version, "op": op, "sku_id": sku, "qty": qty})

    def set_line(self, sku_id: str, qty: int, source: str = "retailer_request", available_at_add: int = 0,
                 unit_conversion: Optional[dict] = None, resolved_by: str = "words") -> Optional[int]:
        """Set (not add) the quantity for a SKU - lines for the same SKU are merged (S1). Returns old qty."""
        if qty <= 0:
            raise ValueError("quantity must be positive")
        old = self.lines.get(sku_id, {}).get("qty")
        if old == qty and sku_id in self.lines:
            return old
        prev = self.lines.get(sku_id, {})
        self.lines[sku_id] = {"qty": int(qty), "source": prev.get("source", source),
                              "available_at_add": int(available_at_add),
                              "unit_conversion": unit_conversion or prev.get("unit_conversion") or {},
                              "resolved_by": resolved_by if not prev else prev.get("resolved_by", resolved_by)}
        self._bump("set", sku_id, qty)
        return old

    def remove_line(self, sku_id: str) -> bool:
        if sku_id in self.lines:
            del self.lines[sku_id]
            self._bump("remove", sku_id, None)
            return True
        return False

    def qty(self, sku_id: str) -> int:
        return self.lines.get(sku_id, {}).get("qty", 0)

    def is_empty(self) -> bool:
        return not self.lines

    def as_dict(self) -> Dict[str, int]:
        return {s: v["qty"] for s, v in self.lines.items()}

    def to_model(self, languages: List[str], cross_sell_offered=None, cross_sell_accepted=None, flags=None,
                 follow_ups=None, audit=None) -> DraftOrder:
        return DraftOrder(
            call_id=self.call_id, retailer_id=self.retailer_id, order_version=max(1, self.version),
            lines=[DraftLine(sku_id=s, quantity_units=v["qty"], source=v["source"],
                             available_at_add=v["available_at_add"],
                             unit_conversion=UnitConversion(**(v.get("unit_conversion") or {})))
                   for s, v in self.lines.items()],
            languages_used=languages, cross_sell_offered=cross_sell_offered, cross_sell_accepted=cross_sell_accepted,
            flags=flags or [], follow_ups=follow_ups or {}, audit=audit or {})
