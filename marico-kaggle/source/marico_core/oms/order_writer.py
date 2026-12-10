"""Idempotent, replay-safe order writer with retries and a dead-letter file.

Same payload a production OMS/queue would receive (Kafka/SQS in the roadmap); here it is orders.jsonl + orders.csv.
A replay of the same idempotency key returns the original record and writes nothing new.
"""
from __future__ import annotations

import csv
import json
import pathlib
import random
import time
from typing import Callable, Dict, List, Optional

from .validator import validate

CSV_FIELDS = ["order_id", "created_at_ist", "retailer_id", "distributor_id", "line_no", "sku_id", "product_name",
              "pack_size", "quantity_units", "selling_unit", "unit_price_inr", "line_value_inr", "order_value_inr",
              "confirmation_status", "readback_version", "call_id", "idempotency_key"]


class TransientError(Exception):
    pass


class OrderWriter:
    def __init__(self, out_dir, data, transport: Optional[Callable[[dict], None]] = None, max_retries: int = 3):
        self.out = pathlib.Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.data = data
        self.transport = transport or (lambda o: None)
        self.max_retries = max_retries
        self.by_key: Dict[str, dict] = {}
        self.stats = {"written": 0, "replayed": 0, "rejected": 0, "retries": 0}
        p = self.out / "orders.jsonl"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                o = json.loads(line)
                self.by_key[o["idempotency_key"]] = o

    def write(self, order: dict) -> dict:
        key = order["idempotency_key"]
        if key in self.by_key:
            self.stats["replayed"] += 1
            return {"status": "replayed", "order": self.by_key[key]}
        errs = validate(order, self.data)
        if errs:
            self.stats["rejected"] += 1
            with open(self.out / "dead_letter.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"order": order, "errors": errs}, ensure_ascii=False) + "\n")
            return {"status": "rejected", "errors": errs}
        for attempt in range(self.max_retries + 1):
            try:
                self.transport(order)
                break
            except TransientError:
                self.stats["retries"] += 1
                time.sleep(min(0.05 * 2 ** attempt, 0.5))
        else:
            with open(self.out / "dead_letter.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"order": order, "errors": ["transport failed after retries"]}) + "\n")
            return {"status": "dead_letter"}
        with open(self.out / "orders.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(order, ensure_ascii=False) + "\n")
        new = not (self.out / "orders.csv").exists()
        with open(self.out / "orders.csv", "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if new:
                w.writeheader()
            for l in order["lines"]:
                w.writerow({**{k: l.get(k) for k in CSV_FIELDS if k in l}, "order_id": order["order_id"],
                            "created_at_ist": order["created_at_ist"], "retailer_id": order["retailer_id"],
                            "distributor_id": order["distributor_id"], "order_value_inr": order["order_value_inr"],
                            "confirmation_status": order["confirmation"]["status"],
                            "readback_version": order["confirmation"]["readback_version"], "call_id": order["call_id"],
                            "idempotency_key": key})
        self.by_key[key] = order
        self.stats["written"] += 1
        return {"status": "written", "order": order}


def flaky_transport(p_fail: float = 0.3, seed: int = 0):
    rng = random.Random(seed)

    def send(order):
        if rng.random() < p_fail:
            raise TransientError("simulated OMS timeout")
    return send
