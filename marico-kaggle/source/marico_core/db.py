"""Workbook -> normalised tables, features, SQLite DB, and an in-memory `Data` accessor."""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import re
import sqlite3
from typing import Dict, List, Optional

import pandas as pd

from .config import as_of_date, cfg_path, lang_iso, load_config
from .textutil import fuzzy_ratio, normalize

SHEETS = ["README", "Retailer_Master", "Product_Master", "Purchase_History", "Distributor_Inventory",
          "Retailer_Preferences", "Call_Scenarios"]

WRITE_TABLES_DDL = """
CREATE TABLE IF NOT EXISTS calls (call_id TEXT PRIMARY KEY, retailer_id TEXT, started_at_ist TEXT, ended_at_ist TEXT,
    outcome TEXT, languages TEXT, order_id TEXT, n_turns INTEGER, summary_json TEXT);
CREATE TABLE IF NOT EXISTS turns (call_id TEXT, turn_no INTEGER, speaker TEXT, text TEXT, lang TEXT, acts TEXT,
    ts_ist TEXT, latency_ms REAL);
CREATE TABLE IF NOT EXISTS orders (order_id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE, call_id TEXT, retailer_id TEXT,
    distributor_id TEXT, created_at_ist TEXT, order_value_inr REAL, status TEXT, payload_json TEXT);
CREATE TABLE IF NOT EXISTS order_lines (order_id TEXT, line_no INTEGER, sku_id TEXT, quantity_units INTEGER,
    unit_price_inr REAL, line_value_inr REAL);
CREATE TABLE IF NOT EXISTS callbacks (id TEXT PRIMARY KEY, call_id TEXT, retailer_id TEXT, created_at_ist TEXT,
    callback_at_ist TEXT, reason TEXT, requested_by TEXT, status TEXT, payload_json TEXT);
CREATE TABLE IF NOT EXISTS complaints (id TEXT PRIMARY KEY, call_id TEXT, retailer_id TEXT, created_at_ist TEXT,
    category TEXT, sku_id TEXT, priority TEXT, status TEXT, payload_json TEXT);
CREATE TABLE IF NOT EXISTS escalations (id TEXT PRIMARY KEY, call_id TEXT, retailer_id TEXT, created_at_ist TEXT,
    escalation_type TEXT, priority TEXT, payload_json TEXT);
CREATE TABLE IF NOT EXISTS dnc_events (id TEXT PRIMARY KEY, call_id TEXT, retailer_id TEXT, created_at_ist TEXT,
    payload_json TEXT);
CREATE TABLE IF NOT EXISTS market_insights (id TEXT PRIMARY KEY, call_id TEXT, retailer_id TEXT, created_at_ist TEXT,
    insight_type TEXT, text TEXT, payload_json TEXT);
CREATE TABLE IF NOT EXISTS security_events (id TEXT PRIMARY KEY, call_id TEXT, retailer_id TEXT, created_at_ist TEXT,
    security_type TEXT, text TEXT, payload_json TEXT);
"""

PACK_RE = re.compile(r"^\s*([\d.]+)\s*(ml|g|kg|litre)\s*$", re.I)


def parse_pack(pack: str):
    m = PACK_RE.match(str(pack))
    if not m:
        raise ValueError(f"unparseable pack size {pack!r}")
    v, u = float(m.group(1)), m.group(2).lower()
    base = v * 1000 if u in ("litre", "kg") else v          # ml or g
    base_unit = "ml" if u in ("ml", "litre") else "g"
    return v, u, base, base_unit


def unit_kind(selling_unit: str) -> str:
    s = str(selling_unit).lower()
    if "sachet" in s:
        return "sachet"
    if "pack" in s:
        return "pack"
    return "piece"


def short_name(row) -> str:
    name = str(row["Product_Name"]).replace(" Coconut Oil", "").strip()
    return f"{name} {row['Pack_Size']}"


def window_split(w: str):
    a, b = str(w).split("-")
    return a.strip(), b.strip()


def normalize_workbook(xlsx_path) -> Dict[str, pd.DataFrame]:
    xl = pd.ExcelFile(xlsx_path)
    missing = [s for s in SHEETS if s not in xl.sheet_names]
    if missing:
        raise ValueError(f"workbook missing sheets: {missing}")
    R = xl.parse("Retailer_Master")
    P = xl.parse("Product_Master")
    H = xl.parse("Purchase_History")
    I = xl.parse("Distributor_Inventory")
    F = xl.parse("Retailer_Preferences")
    S = xl.parse("Call_Scenarios")
    readme = xl.parse("README", header=None)

    retailers = pd.DataFrame({
        "retailer_id": R.Retailer_ID, "name": R.Retailer_Name.str.strip(), "city": R.City.str.strip(),
        "state": R.State, "language": R.Preferred_Language, "lang": R.Preferred_Language.map(lang_iso),
        "outlet_type": R.Outlet_Type, "segment": R.Retailer_Segment, "distributor_id": R.Distributor_ID,
        "contact_id": R.Synthetic_Contact_ID, "est_monthly_sales_inr": R.Estimated_Monthly_Sales_INR.astype(float),
    })
    packs = P.Pack_Size.map(parse_pack)
    skus = pd.DataFrame({
        "sku_id": P.SKU_ID, "brand": P.Brand, "product_name": P.Product_Name, "pack_size": P.Pack_Size,
        "pack_value": [p[0] for p in packs], "pack_unit": [p[1] for p in packs],
        "pack_base": [p[2] for p in packs], "pack_base_unit": [p[3] for p in packs],
        "category": P.Category, "mrp_inr": P.MRP_INR.astype(float),
        "price_inr": P.Distributor_Billing_Price_INR.astype(float), "selling_unit": P.Selling_Unit,
        "unit_kind": P.Selling_Unit.map(unit_kind), "moq_units": P.MOQ_Units.astype(int),
        "short_name": P.apply(short_name, axis=1),
    })
    history = pd.DataFrame({
        "transaction_id": H.Transaction_ID, "retailer_id": H.Retailer_ID, "sku_id": H.SKU_ID,
        "order_date": pd.to_datetime(H.Order_Date).dt.strftime("%Y-%m-%d"),
        "last_qty": H.Last_Order_Quantity_Units.astype(int), "prev_qty": H.Previous_Order_Quantity_Units.astype(int),
        "avg_monthly_qty": H.Average_Monthly_Quantity_Units.astype(float),
        "days_since": H.Days_Since_Last_Order.astype(int),
    })
    inventory = pd.DataFrame({
        "distributor_id": I.Distributor_ID, "sku_id": I.SKU_ID, "available": I.Available_Stock_Units.astype(int),
        "status": I.Stock_Status, "last_updated": pd.to_datetime(I.Last_Updated).dt.strftime("%Y-%m-%d"),
    })
    w = F.Preferred_Calling_Window.map(window_split)
    prefs = pd.DataFrame({
        "retailer_id": F.Retailer_ID, "window": F.Preferred_Calling_Window,
        "window_start": [a for a, _ in w], "window_end": [b for _, b in w],
        "language": F.Preferred_Language, "lang": F.Preferred_Language.map(lang_iso),
        "preferred_brands": F.Preferred_Brands.map(lambda s: "|".join(x.strip() for x in str(s).split(","))),
        "frequency_days": F.Purchase_Frequency_Days.astype(int),
        "typical_order_value_inr": F.Typical_Order_Value_INR.astype(float),
        "cross_sell_label": F.Cross_Sell_Opportunity, "dnc": F.Do_Not_Call_Flag.str.strip().str.lower().eq("yes"),
    })
    scenarios = pd.DataFrame({
        "scenario_id": S.Scenario_ID, "name": S.Scenario_Name, "setup": S.Retailer_Statement_or_Setup,
        "expected_behaviour": S.Expected_Agent_Behaviour, "pass_criteria": S.Pass_Criteria,
    })
    readme_df = pd.DataFrame({"key": readme.iloc[:, 0].astype(str), "value": readme.iloc[:, 1].astype(str)})
    return {"retailers": retailers, "skus": skus, "history": history, "inventory": inventory, "prefs": prefs,
            "scenarios": scenarios, "readme": readme_df}


def build_features(t: Dict[str, pd.DataFrame], overdue_ratio: float = 0.8):
    M = (t["history"].merge(t["retailers"][["retailer_id", "distributor_id"]], on="retailer_id")
         .merge(t["inventory"][["distributor_id", "sku_id", "available", "status"]], on=["distributor_id", "sku_id"], how="left")
         .merge(t["skus"][["sku_id", "brand", "category", "price_inr"]], on="sku_id"))
    M["available"] = M["available"].fillna(0).astype(int)
    M["cover_days"] = 30.0 * M.last_qty / M.avg_monthly_qty
    M["sku_ratio"] = M.days_since / M.cover_days
    M["value_inr"] = M.avg_monthly_qty * M.price_inr
    M["in_stock"] = M.available > 0
    M["overdue"] = M.sku_ratio >= overdue_ratio
    fs = M[["retailer_id", "sku_id", "distributor_id", "brand", "category", "last_qty", "prev_qty", "avg_monthly_qty",
            "days_since", "order_date", "cover_days", "sku_ratio", "value_inr", "available", "status", "in_stock", "overdue"]]

    rows = []
    for rid, d in M.groupby("retailer_id"):
        tot = d.value_inr.sum()
        ov = d.value_inr[d.overdue].sum()
        act = d.value_inr[d.overdue & d.in_stock].sum()
        rows.append({"retailer_id": rid, "monthly_value_inr": tot,
                     "overdue_value_share": ov / tot if tot else 0.0,
                     "actionable_share": act / tot if tot else 0.0,
                     "n_overdue": int(d.overdue.sum()), "n_actionable_overdue": int((d.overdue & d.in_stock).sum()),
                     "n_zero_stock_history": int((d.available == 0).sum()),
                     "min_days_since": int(d.days_since.min())})
    fr = pd.DataFrame(rows).merge(t["prefs"][["retailer_id", "window", "window_start", "window_end", "frequency_days", "dnc",
                                                "cross_sell_label"]], on="retailer_id")
    fr = fr.merge(t["retailers"][["retailer_id", "segment", "lang", "distributor_id"]], on="retailer_id")
    return fs.reset_index(drop=True), fr


def build_database(xlsx_path, out_dir=None) -> Dict[str, str]:
    out = pathlib.Path(out_dir or cfg_path("data", "processed"))
    out.mkdir(parents=True, exist_ok=True)
    t = normalize_workbook(xlsx_path)
    fs, fr = build_features(t)
    t["features_sku"], t["features_retailer"] = fs, fr
    paths = {}
    for name, df in t.items():
        if name == "readme":
            continue
        p = out / f"{name}.parquet"
        df.to_parquet(p, index=False)
        paths[name] = str(p)
    dbp = out / "marico.db"
    if dbp.exists():
        dbp.unlink()
    con = sqlite3.connect(dbp)
    for name, df in t.items():
        df.to_sql(name, con, index=False)
    con.executescript(WRITE_TABLES_DDL)
    con.commit()
    con.close()
    paths["db"] = str(dbp)
    return paths


def connect(db_path) -> sqlite3.Connection:
    con = sqlite3.connect(str(db_path), check_same_thread=False)
    con.executescript(WRITE_TABLES_DDL)
    return con


class Data:
    """Read-only, in-memory view of the processed tables (fast lookups for tools and logic)."""

    def __init__(self, processed_dir=None):
        d = pathlib.Path(processed_dir or cfg_path("data", "processed"))
        self.dir = d
        rd = lambda n: pd.read_parquet(d / f"{n}.parquet")  # noqa: E731
        self.retailers, self.skus, self.history = rd("retailers"), rd("skus"), rd("history")
        self.inventory, self.prefs, self.scenarios = rd("inventory"), rd("prefs"), rd("scenarios")
        self.fsku, self.fret = rd("features_sku"), rd("features_retailer")
        self.as_of = as_of_date()
        self._r = {r["retailer_id"]: r for r in self.retailers.to_dict("records")}
        self._p = {r["retailer_id"]: r for r in self.prefs.to_dict("records")}
        self._s = {r["sku_id"]: r for r in self.skus.to_dict("records")}
        self._stock = {(r["distributor_id"], r["sku_id"]): int(r["available"]) for r in self.inventory.to_dict("records")}
        self._status = {(r["distributor_id"], r["sku_id"]): r["status"] for r in self.inventory.to_dict("records")}
        self._h: Dict[str, List[dict]] = {}
        for r in self.history.to_dict("records"):
            self._h.setdefault(r["retailer_id"], []).append(r)
        self._fs: Dict[tuple, dict] = {(r["retailer_id"], r["sku_id"]): r for r in self.fsku.to_dict("records")}
        self._fr = {r["retailer_id"]: r for r in self.fret.to_dict("records")}
        self._contact = {r["contact_id"].upper(): r["retailer_id"] for r in self._r.values()}

    # --- retailers -------------------------------------------------------------------------------
    def retailer_ids(self) -> List[str]:
        return list(self._r)

    def retailer(self, rid: str) -> dict:
        r = dict(self._r[rid])
        p = self._p.get(rid, {})
        r.update({k: v for k, v in p.items() if k not in ("language", "lang")})
        r["preferred_brands"] = [b for b in str(p.get("preferred_brands", "")).split("|") if b]
        return r

    def exists(self, rid: str) -> bool:
        return rid in self._r

    def by_contact(self, contact_id: str) -> Optional[str]:
        c = str(contact_id).strip().upper().replace(" ", "")
        if re.fullmatch(r"\d{1,4}", c):
            c = f"TEST-{int(c):04d}"
        return self._contact.get(c)

    def find_by_name(self, text: str, city: Optional[str] = None, threshold: float = 0.84) -> List[str]:
        """Fuzzy match shop names (and optionally a city) mentioned in free text."""
        t = normalize(text)
        hits = []
        for rid, r in self._r.items():
            nm = normalize(r["name"])
            score = 1.0 if nm in t else max(
                (fuzzy_ratio(nm, t[i:i + len(nm)]) for i in range(0, max(1, len(t) - len(nm) + 1))), default=0.0)
            if score >= threshold:
                hits.append(rid)
        if city:
            c = normalize(city)
            hits = [h for h in hits if normalize(self._r[h]["city"]) == c or fuzzy_ratio(normalize(self._r[h]["city"]), c) >= 0.85]
        return hits

    def cities_in(self, text: str) -> List[str]:
        t = normalize(text)
        return sorted({r["city"] for r in self._r.values() if normalize(r["city"]) in t})

    # --- catalogue / stock -----------------------------------------------------------------------
    def sku(self, sid: str) -> dict:
        return dict(self._s[sid])

    def sku_ids(self) -> List[str]:
        return list(self._s)

    def snapshot_stock(self, distributor_id: str, sku_id: str) -> int:
        return self._stock.get((distributor_id, sku_id), 0)

    def snapshot_status(self, distributor_id: str, sku_id: str) -> str:
        return self._status.get((distributor_id, sku_id), "Out of stock")

    # --- history / features ----------------------------------------------------------------------
    def history_rows(self, rid: str) -> List[dict]:
        return [dict(r) for r in self._h.get(rid, [])]

    def history_row(self, rid: str, sid: str) -> Optional[dict]:
        for r in self._h.get(rid, []):
            if r["sku_id"] == sid:
                return dict(r)
        return None

    def history_skus(self, rid: str) -> List[str]:
        return [r["sku_id"] for r in self._h.get(rid, [])]

    def sku_features(self, rid: str, sid: str) -> Optional[dict]:
        r = self._fs.get((rid, sid))
        return dict(r) if r else None

    def retailer_features(self, rid: str) -> dict:
        return dict(self._fr[rid])

    def retailer_names(self) -> Dict[str, str]:
        return {rid: r["name"] for rid, r in self._r.items()}


def summary_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
