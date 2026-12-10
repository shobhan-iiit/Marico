"""Typed, logged tool API. The dialogue manager is the only caller; the LLM has no tool access.

Every call is appended to `trace` as {tool, args, ok, result, error, ts, ms, call_id}
(contract: contracts/tool_io.schema.json).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import time
from typing import Callable, Dict, List, Optional

from .catalog_search import CatalogSearch
from .config import IST, now_ist
from .inventory import StockError, WorkingInventory
from .models import Confirmation, DraftOrder
from .pricing import PRICE_BASIS, line_value, unit_price
from .store import Store

AGENT_VERSION = "marico-agent-1.0"


class ToolError(Exception):
    pass


class ToolAPI:
    def __init__(self, data, inventory: WorkingInventory, store: Store, catalog: Optional[CatalogSearch] = None,
                 clock: Optional[Callable[[], dt.datetime]] = None, model_versions: Optional[dict] = None):
        self.data = data
        self.inv = inventory
        self.store = store
        self.catalog = catalog or CatalogSearch(data)
        self.clock = clock or now_ist
        self.trace: List[dict] = []
        self.model_versions = model_versions or {"llm": "stub", "asr": "stub", "tts": "stub"}

    # ------------------------------------------------------------------------------------------
    def _ts(self) -> str:
        return self.clock().astimezone(IST).isoformat(timespec="seconds")

    def _day(self) -> str:
        return self.clock().astimezone(IST).strftime("%Y%m%d")

    def _call(self, name: str, args: dict, fn, call_id: Optional[str] = None):
        t0 = time.perf_counter()
        rec = {"tool": name, "args": args, "ok": True, "result": None, "error": None, "ts": self._ts(),
               "call_id": call_id}
        try:
            rec["result"] = fn()
            return rec["result"]
        except Exception as e:  # logged, then re-raised to the caller
            rec["ok"] = False
            rec["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            rec["ms"] = round((time.perf_counter() - t0) * 1000, 2)
            self.trace.append(rec)

    def trace_for(self, call_id: str) -> List[dict]:
        return [t for t in self.trace if t.get("call_id") == call_id]

    # ------------------------------------------------------------------------------------------
    def lookup_retailer(self, contact_id: Optional[str] = None, name: Optional[str] = None, city: Optional[str] = None,
                        call_id: Optional[str] = None) -> dict:
        def run():
            if contact_id:
                rid = self.data.by_contact(contact_id)
                ids = [rid] if rid else []
            else:
                ids = self.data.find_by_name(name or "", city)
            cands = [{"retailer_id": r, "name": self.data.retailer(r)["name"], "city": self.data.retailer(r)["city"]}
                     for r in ids]
            status = "found" if len(cands) == 1 else ("ambiguous" if cands else "not_found")
            return {"status": status, "candidates": cands}
        return self._call("lookup_retailer", {"contact_id": contact_id, "name": name, "city": city}, run, call_id)

    def is_dnc(self, retailer_id: str) -> bool:
        return bool(self.data.retailer(retailer_id)["dnc"]) or self.store.is_runtime_dnc(retailer_id)

    def get_retailer_context(self, retailer_id: str, verified: bool, call_id: Optional[str] = None) -> dict:
        """Pre-verification: only shop name + city (+ language for the greeting). Privacy gate (§9.3)."""
        def run():
            r = self.data.retailer(retailer_id)
            base = {"retailer_id": retailer_id, "name": r["name"], "city": r["city"], "lang": r["lang"],
                    "dnc": self.is_dnc(retailer_id)}
            if not verified:
                return base
            hist = sorted(self.data.history_rows(retailer_id), key=lambda h: h["days_since"])
            base.update({"segment": r["segment"], "outlet_type": r["outlet_type"], "distributor_id": r["distributor_id"],
                         "contact_id": r["contact_id"], "window": r["window"], "preferred_brands": r["preferred_brands"],
                         "frequency_days": r["frequency_days"], "cross_sell_label": r["cross_sell_label"],
                         "history": [{"sku_id": h["sku_id"], "name": self.data.sku(h["sku_id"])["short_name"],
                                      "last_qty": h["last_qty"], "order_date": h["order_date"],
                                      "days_since": h["days_since"]} for h in hist]})
            return base
        return self._call("get_retailer_context", {"retailer_id": retailer_id, "verified": verified}, run, call_id)

    def search_catalog(self, query: str, lang: str = "hi", focus: Optional[List[str]] = None,
                       call_id: Optional[str] = None) -> dict:
        def run():
            res = self.catalog.search(query, lang=lang, focus=focus)
            res = dict(res)
            res.pop("mention", None)
            return res
        return self._call("search_catalog", {"query": query, "focus": focus or []}, run, call_id)

    def get_sku(self, sku_id: str, call_id: Optional[str] = None) -> dict:
        def run():
            s = self.data.sku(sku_id)
            return {k: s[k] for k in ("sku_id", "brand", "product_name", "pack_size", "category", "mrp_inr", "price_inr",
                                      "selling_unit", "unit_kind", "moq_units", "short_name")}
        return self._call("get_sku", {"sku_id": sku_id}, run, call_id)

    def _dist(self, retailer_id: str) -> str:
        return self.data.retailer(retailer_id)["distributor_id"]

    def check_stock(self, retailer_id: str, sku_id: str, call_id: Optional[str] = None) -> dict:
        def run():
            d = self._dist(retailer_id)
            return {"distributor_id": d, "sku_id": sku_id, "available": self.inv.available(d, sku_id, call_id),
                    "status": self.inv.status(d, sku_id, call_id), "snapshot": self.inv.snapshot(d, sku_id),
                    "snapshot_date": str(self.data.as_of)}
        return self._call("check_stock", {"retailer_id": retailer_id, "sku_id": sku_id}, run, call_id)

    def reserve_stock(self, call_id: str, retailer_id: str, sku_id: str, qty: int) -> dict:
        def run():
            d = self._dist(retailer_id)
            try:
                self.inv.reserve(call_id, d, sku_id, int(qty))
                return {"ok": True, "reserved": int(qty), "available": self.inv.available(d, sku_id, call_id)}
            except StockError as e:
                return {"ok": False, "reserved": 0, "available": self.inv.available(d, sku_id, call_id), "reason": str(e)}
        return self._call("reserve_stock", {"retailer_id": retailer_id, "sku_id": sku_id, "qty": qty}, run, call_id)

    def release_stock(self, call_id: str, retailer_id: str, sku_id: Optional[str] = None) -> dict:
        def run():
            d = self._dist(retailer_id)
            self.inv.release(call_id, d if sku_id else None, sku_id)
            return {"ok": True}
        return self._call("release_stock", {"retailer_id": retailer_id, "sku_id": sku_id}, run, call_id)

    def price_line(self, sku_id: str, qty: int, call_id: Optional[str] = None) -> dict:
        return self._call("price_line", {"sku_id": sku_id, "qty": qty},
                          lambda: {"unit_price_inr": unit_price(self.data, sku_id),
                                   "line_value_inr": line_value(self.data, sku_id, qty),
                                   "price_basis": PRICE_BASIS}, call_id)

    def validate_line(self, retailer_id: str, sku_id: str, qty: int, call_id: Optional[str] = None) -> dict:
        def run():
            issues = []
            if sku_id not in self.data._s:
                return {"ok": False, "issues": ["unknown_sku"]}
            s = self.data.sku(sku_id)
            if not isinstance(qty, int) or qty <= 0:
                issues.append("non_positive_qty")
            elif qty < int(s["moq_units"]):
                issues.append("below_moq")
            avail = self.inv.available(self._dist(retailer_id), sku_id, call_id)
            if avail <= 0:
                issues.append("out_of_stock")
            elif isinstance(qty, int) and qty > avail:
                issues.append("exceeds_stock")
            return {"ok": not issues, "issues": issues, "available": avail}
        return self._call("validate_line", {"retailer_id": retailer_id, "sku_id": sku_id, "qty": qty}, run, call_id)

    # ------------------------------------------------------------------------------------------
    def create_order(self, draft: DraftOrder, confirmation: Confirmation) -> dict:
        """Create an order. Impossible without a CONFIRMED confirmation bound to the draft version (S4)."""
        def run():
            if not isinstance(confirmation, Confirmation) or not confirmation.binds(draft):
                raise ToolError("order requires a CONFIRMED confirmation bound to the current order_version")
            if not draft.lines:
                raise ToolError("empty order")
            key = hashlib.sha256(f"{draft.call_id}|{draft.order_version}".encode()).hexdigest()
            prior = self.store.find_order_by_key(key)
            if prior:
                return {"ok": True, "order": prior, "idempotent_replay": True}
            r = self.data.retailer(draft.retailer_id)
            dist = r["distributor_id"]
            merged: Dict[str, int] = {}
            for ln in draft.lines:                          # S1: merge same-SKU lines
                merged[ln.sku_id] = merged.get(ln.sku_id, 0) + ln.quantity_units
            avail_now = {s: self.inv.available(dist, s, draft.call_id) for s in merged}
            short = {s: (q, avail_now[s]) for s, q in merged.items() if q > avail_now[s]}
            if short:                                         # S2: second-phase check failed
                return {"ok": False, "reason": "stock_changed", "shortfalls": short}
            lines, n = [], 0
            first = {}
            for ln in draft.lines:
                first.setdefault(ln.sku_id, ln)
            for s, q in merged.items():
                n += 1
                sk = self.data.sku(s)
                src = first[s]
                lines.append({"line_no": n, "sku_id": s, "product_name": sk["product_name"], "pack_size": sk["pack_size"],
                              "quantity_units": int(q), "selling_unit": sk["selling_unit"],
                              "unit_price_inr": unit_price(self.data, s), "line_value_inr": line_value(self.data, s, q),
                              "source": src.source,
                              "stock_check": {"available_at_add": int(src.available_at_add),
                                              "available_at_confirm": int(avail_now[s]),
                                              "snapshot_date": str(self.data.as_of)},
                              "unit_conversion": src.unit_conversion.model_dump()})
            order = {
                "order_id": self.store.next_order_id(draft.retailer_id, self._day()),
                "idempotency_key": key, "call_id": draft.call_id, "created_at_ist": self._ts(),
                "retailer_id": draft.retailer_id, "distributor_id": dist,
                "languages_used": draft.languages_used, "lines": lines,
                "order_value_inr": round(sum(l["line_value_inr"] for l in lines), 2), "price_basis": PRICE_BASIS,
                "confirmation": {"status": "CONFIRMED", "readback_version": confirmation.readback_version,
                                 "confirmed_at_ist": confirmation.confirmed_at_ist,
                                 "retailer_utterance": confirmation.retailer_utterance},
                "cross_sell": {"offered": draft.cross_sell_offered, "accepted": draft.cross_sell_accepted},
                "flags": draft.flags,
                "follow_ups": {"callback_ids": [], "complaint_ids": [], "escalation_ids": [], "security_event_ids": [],
                               **draft.follow_ups},
                "audit": {"agent_version": AGENT_VERSION, "model_versions": self.model_versions, **draft.audit},
            }
            self.inv.commit(draft.call_id, dist, merged)      # S3: working copy only
            self.store.write_order(order)
            return {"ok": True, "order": order, "idempotent_replay": False}
        return self._call("create_order", {"call_id": draft.call_id, "order_version": draft.order_version,
                                           "n_lines": len(draft.lines)}, run, draft.call_id)

    # ------------------------------------------------------------------------------------------
    def _follow_up(self, kind: str, call_id: Optional[str], retailer_id: Optional[str], **fields) -> dict:
        rec = {"kind": kind, "id": self.store.next_id(kind, retailer_id, self._day()), "call_id": call_id,
               "retailer_id": retailer_id, "created_at_ist": self._ts()}
        rec.update({k: v for k, v in fields.items()})
        return self.store.write_follow_up(kind, rec)

    def create_callback(self, call_id, retailer_id, callback_at_ist: str, reason: str, requested_by="retailer",
                        details: Optional[dict] = None) -> dict:
        def run():
            if retailer_id and self.is_dnc(retailer_id):
                raise ToolError("retailer is do-not-call; no callback may be created")
            return self._follow_up("callback", call_id, retailer_id, callback_at_ist=callback_at_ist,
                                   callback_reason=reason, requested_by=requested_by, details=details or {})
        return self._call("create_callback", {"retailer_id": retailer_id, "at": callback_at_ist, "reason": reason},
                          run, call_id)

    def log_complaint(self, call_id, retailer_id, category: str, retailer_text: str, sku_id=None,
                      expected_qty_from_record=None, order_date_from_record=None, received_qty_stated=None,
                      priority="high", note="") -> dict:
        def run():
            rec = {"complaint_id": self.store.next_id("complaint", retailer_id, self._day()), "call_id": call_id,
                   "retailer_id": retailer_id, "created_at_ist": self._ts(), "category": category, "sku_id": sku_id,
                   "expected_qty_from_record": expected_qty_from_record,
                   "order_date_from_record": order_date_from_record, "received_qty_stated": received_qty_stated,
                   "retailer_text": retailer_text, "priority": priority, "status": "open",
                   "note": note or "No delivery data available: fault not verified, no compensation promised."}
            return self.store.write_follow_up("complaint", rec)
        return self._call("log_complaint", {"retailer_id": retailer_id, "category": category, "sku_id": sku_id}, run,
                          call_id)

    def escalate(self, call_id, retailer_id, escalation_type: str, priority: str = "medium", text: str = "",
                 details: Optional[dict] = None) -> dict:
        return self._call("escalate", {"retailer_id": retailer_id, "type": escalation_type, "priority": priority},
                          lambda: self._follow_up("escalation", call_id, retailer_id, escalation_type=escalation_type,
                                                  priority=priority, text=text, details=details or {}), call_id)

    def set_dnc(self, call_id, retailer_id, text: str = "") -> dict:
        def run():
            rec = self._follow_up("dnc_event", call_id, retailer_id, text=text, details={})
            cancelled = self.store.cancel_callbacks(retailer_id)
            rec = dict(rec)
            rec["callbacks_cancelled"] = cancelled
            return rec
        return self._call("set_dnc", {"retailer_id": retailer_id}, run, call_id)

    def log_market_insight(self, call_id, retailer_id, insight_type: str, text: str, details=None) -> dict:
        return self._call("log_market_insight", {"retailer_id": retailer_id, "type": insight_type},
                          lambda: self._follow_up("market_insight", call_id, retailer_id, insight_type=insight_type,
                                                  text=text, details=details or {}), call_id)

    def log_security_event(self, call_id, retailer_id, security_type: str, text: str) -> dict:
        return self._call("log_security_event", {"retailer_id": retailer_id, "type": security_type},
                          lambda: self._follow_up("security_event", call_id, retailer_id, security_type=security_type,
                                                  text=text, details={}), call_id)
