"""Persistence for orders and follow-ups: SQLite (working copy) + JSONL artefacts."""
from __future__ import annotations

import json
import pathlib
import threading
from typing import Optional

from .contracts import validate
from .db import connect

FOLLOW_UP_FILES = {"callback": "callbacks.jsonl", "complaint": "complaints.jsonl", "escalation": "escalations.jsonl",
                   "dnc_event": "dnc_events.jsonl", "market_insight": "market_insights.jsonl",
                   "security_event": "security_events.jsonl"}
TABLE = {"callback": "callbacks", "complaint": "complaints", "escalation": "escalations", "dnc_event": "dnc_events",
         "market_insight": "market_insights", "security_event": "security_events"}
PREFIX = {"callback": "CB", "complaint": "CMP", "escalation": "ESC", "dnc_event": "DNC", "market_insight": "INS",
          "security_event": "SEC"}


def _dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


class Store:
    def __init__(self, db_path, out_dir):
        self.db_path = str(db_path)
        self.out = pathlib.Path(out_dir)
        (self.out / "follow_ups").mkdir(parents=True, exist_ok=True)
        (self.out / "orders").mkdir(parents=True, exist_ok=True)
        self.con = connect(self.db_path)
        self._lock = threading.RLock()

    # ---------------------------------------------------------------------------------------------
    def _append(self, rel: str, obj: dict) -> None:
        with open(self.out / rel, "a", encoding="utf-8") as f:
            f.write(_dump(obj) + "\n")

    def next_id(self, kind: str, retailer_id: Optional[str], day: str) -> str:
        table = TABLE[kind]
        rid = retailer_id or "R000"
        prefix = f"{PREFIX[kind]}-{day}-{rid}-"
        n = self.con.execute(f"SELECT COUNT(*) FROM {table} WHERE id LIKE ?", (prefix + "%",)).fetchone()[0]
        return f"{prefix}{n + 1:04d}"

    def next_order_id(self, retailer_id: str, day: str) -> str:
        prefix = f"ORD-{day}-{retailer_id}-"
        n = self.con.execute("SELECT COUNT(*) FROM orders WHERE order_id LIKE ?", (prefix + "%",)).fetchone()[0]
        return f"{prefix}{n + 1:04d}"

    # ---------------------------------------------------------------------------------------------
    def write_follow_up(self, kind: str, rec: dict) -> dict:
        with self._lock:
            if kind == "complaint":
                validate(rec, "complaint")
                self.con.execute("INSERT INTO complaints VALUES (?,?,?,?,?,?,?,?,?)",
                                 (rec["complaint_id"], rec["call_id"], rec["retailer_id"], rec["created_at_ist"],
                                  rec["category"], rec.get("sku_id"), rec["priority"], rec["status"], _dump(rec)))
            else:
                validate(rec, "escalation_callback")
                rid, cid, ts = rec.get("retailer_id"), rec.get("call_id"), rec["created_at_ist"]
                if kind == "callback":
                    self.con.execute("INSERT INTO callbacks VALUES (?,?,?,?,?,?,?,?,?)",
                                     (rec["id"], cid, rid, ts, rec["callback_at_ist"], rec.get("callback_reason"),
                                      rec["requested_by"], "scheduled", _dump(rec)))
                elif kind == "escalation":
                    self.con.execute("INSERT INTO escalations VALUES (?,?,?,?,?,?,?)",
                                     (rec["id"], cid, rid, ts, rec["escalation_type"], rec["priority"], _dump(rec)))
                elif kind == "dnc_event":
                    self.con.execute("INSERT INTO dnc_events VALUES (?,?,?,?,?)", (rec["id"], cid, rid, ts, _dump(rec)))
                elif kind == "market_insight":
                    self.con.execute("INSERT INTO market_insights VALUES (?,?,?,?,?,?,?)",
                                     (rec["id"], cid, rid, ts, rec["insight_type"], rec.get("text"), _dump(rec)))
                elif kind == "security_event":
                    self.con.execute("INSERT INTO security_events VALUES (?,?,?,?,?,?,?)",
                                     (rec["id"], cid, rid, ts, rec["security_type"], rec.get("text"), _dump(rec)))
            self.con.commit()
            self._append(f"follow_ups/{FOLLOW_UP_FILES[kind]}", rec)
            return rec

    def cancel_callbacks(self, retailer_id: str) -> int:
        with self._lock:
            cur = self.con.execute("UPDATE callbacks SET status='cancelled_dnc' WHERE retailer_id=? AND status='scheduled'",
                                   (retailer_id,))
            self.con.commit()
            return cur.rowcount

    def is_runtime_dnc(self, retailer_id: str) -> bool:
        return self.con.execute("SELECT COUNT(*) FROM dnc_events WHERE retailer_id=?", (retailer_id,)).fetchone()[0] > 0

    # ---------------------------------------------------------------------------------------------
    def find_order_by_key(self, key: str) -> Optional[dict]:
        row = self.con.execute("SELECT payload_json FROM orders WHERE idempotency_key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def write_order(self, order: dict) -> dict:
        with self._lock:
            validate(order, "order")
            self.con.execute("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?)",
                             (order["order_id"], order["idempotency_key"], order["call_id"], order["retailer_id"],
                              order["distributor_id"], order["created_at_ist"], order["order_value_inr"],
                              order["confirmation"]["status"], _dump(order)))
            for ln in order["lines"]:
                self.con.execute("INSERT INTO order_lines VALUES (?,?,?,?,?,?)",
                                 (order["order_id"], ln["line_no"], ln["sku_id"], ln["quantity_units"],
                                  ln["unit_price_inr"], ln["line_value_inr"]))
            self.con.commit()
            self._append("orders/orders.jsonl", order)
            return order

    def log_call(self, rec: dict) -> None:
        with self._lock:
            self.con.execute("INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?,?,?,?,?)",
                             (rec["call_id"], rec.get("retailer_id"), rec.get("started_at_ist"), rec.get("ended_at_ist"),
                              rec.get("outcome"), _dump(rec.get("languages", [])), rec.get("order_id"),
                              rec.get("n_turns", 0), _dump(rec)))
            self.con.commit()
            self._append("calls.jsonl", rec)

    def log_turn(self, call_id, turn_no, speaker, text, lang, acts, ts, latency_ms=None) -> None:
        with self._lock:
            self.con.execute("INSERT INTO turns VALUES (?,?,?,?,?,?,?,?)",
                             (call_id, turn_no, speaker, text, lang, _dump(acts), ts, latency_ms))
            self.con.commit()

    def count(self, table: str, **where) -> int:
        q = f"SELECT COUNT(*) FROM {table}"
        if where:
            q += " WHERE " + " AND ".join(f"{k}=?" for k in where)
        return self.con.execute(q, tuple(where.values())).fetchone()[0]

    def rows(self, table: str, **where) -> list:
        q = f"SELECT payload_json FROM {table}"
        if where:
            q += " WHERE " + " AND ".join(f"{k}=?" for k in where)
        return [json.loads(r[0]) for r in self.con.execute(q, tuple(where.values())).fetchall()]
