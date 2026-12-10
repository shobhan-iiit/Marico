"""Copy-on-write working inventory (invariants S1-S3).

The snapshot from the workbook is never mutated. Each run (test or call session) gets its
own WorkingInventory: confirmed orders decrement only this working copy; open drafts hold
per-call reservations so two concurrent calls cannot both take the last units.
"""
from __future__ import annotations

import threading
from typing import Dict, Optional, Tuple

from .config import load_config

Key = Tuple[str, str]  # (distributor_id, sku_id)


class StockError(Exception):
    pass


class WorkingInventory:
    def __init__(self, data):
        self.data = data
        self._snapshot: Dict[Key, int] = dict(data._stock)
        self._committed: Dict[Key, int] = {}
        self._reserved: Dict[str, Dict[Key, int]] = {}     # call_id -> key -> qty
        self._lock = threading.RLock()
        self.low_max = int(load_config().get("low_stock_max_units", 15))

    # ----- queries --------------------------------------------------------------------------------
    def snapshot(self, dist: str, sku: str) -> int:
        return self._snapshot.get((dist, sku), 0)

    def reserved_by_others(self, dist: str, sku: str, call_id: Optional[str]) -> int:
        return sum(r.get((dist, sku), 0) for cid, r in self._reserved.items() if cid != call_id)

    def reserved_by(self, call_id: str, dist: str, sku: str) -> int:
        return self._reserved.get(call_id, {}).get((dist, sku), 0)

    def available(self, dist: str, sku: str, call_id: Optional[str] = None) -> int:
        """Units this call may still put on its draft (own reservation counted as available)."""
        with self._lock:
            return max(0, self.snapshot(dist, sku) - self._committed.get((dist, sku), 0)
                       - self.reserved_by_others(dist, sku, call_id))

    def status(self, dist: str, sku: str, call_id: Optional[str] = None) -> str:
        a = self.available(dist, sku, call_id)
        if a <= 0:
            return "Out of stock"
        return "Low stock" if a <= self.low_max else "Available"

    # ----- mutations ------------------------------------------------------------------------------
    def reserve(self, call_id: str, dist: str, sku: str, qty: int) -> None:
        """Set this call's reservation for the SKU to `qty` (absolute, merged per SKU: S1)."""
        with self._lock:
            if qty < 0:
                raise StockError("negative quantity")
            if qty > self.available(dist, sku, call_id):
                raise StockError(f"{sku}@{dist}: requested {qty} > available {self.available(dist, sku, call_id)}")
            if qty == 0:
                self._reserved.get(call_id, {}).pop((dist, sku), None)
            else:
                self._reserved.setdefault(call_id, {})[(dist, sku)] = qty

    def release(self, call_id: str, dist: Optional[str] = None, sku: Optional[str] = None) -> None:
        with self._lock:
            if dist is None:
                self._reserved.pop(call_id, None)
            else:
                self._reserved.get(call_id, {}).pop((dist, sku), None)

    def commit(self, call_id: str, dist: str, lines: Dict[str, int]) -> None:
        """Second-phase check + decrement of the working copy (S2/S3). All-or-nothing."""
        with self._lock:
            for sku, q in lines.items():
                if q > self.available(dist, sku, call_id):
                    raise StockError(f"{sku}: {q} > {self.available(dist, sku, call_id)} at confirm")
            for sku, q in lines.items():
                self._committed[(dist, sku)] = self._committed.get((dist, sku), 0) + q
            self.release(call_id)

    def committed_total(self, dist: str, sku: str) -> int:
        return self._committed.get((dist, sku), 0)
