"""When to call (§8.1): SKU-level overdue value share + capacity-ranked daily list + cadence guard."""
from __future__ import annotations

import datetime as dt
from typing import Dict, List, Optional

import pandas as pd

from ..config import IST, load_config, load_policy


def _p():
    return load_policy().get("call_planner", {})


def _hm(s: str) -> dt.time:
    h, m = s.split(":")
    return dt.time(int(h), int(m))


def dial_window(window_start: str, window_end: str):
    """Window start+5 min to end-10 min, clipped to calling hours 09:00-20:00."""
    cfg = load_config()
    ms, me = cfg["window_margin_min"]["start"], cfg["window_margin_min"]["end"]
    base = dt.datetime(2000, 1, 1)
    a = (dt.datetime.combine(base, _hm(window_start)) + dt.timedelta(minutes=ms)).time()
    b = (dt.datetime.combine(base, _hm(window_end)) - dt.timedelta(minutes=me)).time()
    lo, hi = _hm(cfg["calling_hours"]["start"]), _hm(cfg["calling_hours"]["end"])
    return max(a, lo), min(b, hi)


def can_dial_now(data, retailer_id: str, now: dt.datetime) -> (bool, str):
    r = data.retailer(retailer_id)
    if r["dnc"]:
        return False, "do-not-call"
    a, b = dial_window(r["window_start"], r["window_end"])
    t = now.astimezone(IST).time()
    if not (a <= t <= b):
        return False, f"outside dial window {a:%H:%M}-{b:%H:%M}"
    return True, "inside window"


def window_fit(data, retailer_id: str, now: Optional[dt.datetime]) -> float:
    if now is None:
        return 1.0                       # daily planning: each retailer is slotted into its own window
    r = data.retailer(retailer_id)
    a, b = dial_window(r["window_start"], r["window_end"])
    t = now.astimezone(IST).time()
    if a <= t <= b:
        return 1.0
    if _hm(r["window_start"]) <= t <= _hm(r["window_end"]):
        return 0.5
    return 0.0


def cadence_ready(days_since_last_contact: Optional[float], frequency_days: int) -> float:
    if days_since_last_contact is None:  # no contact log in the data -> starts at 1, maintained in `calls`
        return 1.0
    return min(1.0, days_since_last_contact / max(1, frequency_days))


def features(data, contact_log: Optional[Dict[str, float]] = None, now: Optional[dt.datetime] = None) -> pd.DataFrame:
    p = _p()
    w = p.get("weights", {})
    segw = p.get("segment_weight", {})
    fr = data.fret.copy()
    callable_mask = ~fr.dnc
    vmax, vmin = fr.loc[callable_mask, "monthly_value_inr"].max(), fr.loc[callable_mask, "monthly_value_inr"].min()
    rows = []
    for r in fr.to_dict("records"):
        rid = r["retailer_id"]
        vn = (r["monthly_value_inr"] - vmin) / (vmax - vmin) if vmax > vmin else 0.5
        cr = cadence_ready((contact_log or {}).get(rid), r["frequency_days"])
        sw = segw.get(r["segment"], 0.5)
        wf = window_fit(data, rid, now)
        prio = (w.get("actionable_share", .45) * r["actionable_share"] + w.get("value_norm", .25) * vn
                + w.get("cadence_ready", .15) * cr + w.get("segment_weight", .10) * sw + w.get("window_fit", .05) * wf)
        rows.append({**r, "value_norm": vn, "cadence_ready": cr, "segment_weight": sw, "window_fit": wf,
                     "priority": round(float(prio), 4)})
    return pd.DataFrame(rows)


def eligibility(row: dict) -> (str, str):
    """-> (status, reason) with status in {eligible, excluded, deferred}."""
    p = _p()
    if row["dnc"]:
        return "excluded", "Do_Not_Call_Flag = Yes"
    if row["cadence_ready"] < 1.0:
        return "deferred", "already contacted in the current cadence period"
    ratio = row["actionable_share"] / row["overdue_value_share"] if row["overdue_value_share"] else 0.0
    if row["n_actionable_overdue"] < p.get("min_actionable_overdue_skus", 3) or ratio < p.get("min_actionable_to_overdue", .5):
        return "deferred", (f"only {row['n_actionable_overdue']} due SKUs in stock at {row['distributor_id']} "
                            f"(actionable/overdue {ratio:.2f}) -> distributor stock alert")
    return "eligible", "eligible"


def reason_string(row: dict) -> str:
    return (f"{row['n_overdue']}/10 history SKUs due ({100 * row['overdue_value_share']:.0f}% of monthly value), "
            f"{row['n_actionable_overdue']} of them in stock at {row['distributor_id']} "
            f"({100 * row['actionable_share']:.0f}% actionable); monthly value Rs {row['monthly_value_inr']:,.0f}; "
            f"segment {row['segment']}; window {row['window']}; priority {row['priority']:.3f}")


def daily_call_list(data, capacity_per_window: Optional[Dict[str, int]] = None,
                    contact_log: Optional[Dict[str, float]] = None) -> pd.DataFrame:
    """Capacity-ranked list: top-N by priority inside each calling window (a threshold would select ~everyone)."""
    cap = capacity_per_window or _p().get("default_capacity_per_window", {})
    f = features(data, contact_log)
    out: List[dict] = []
    for r in f.to_dict("records"):
        status, why = eligibility(r)
        out.append({**r, "status": status, "status_reason": why, "reason": reason_string(r)})
    df = pd.DataFrame(out)
    df["rank_in_window"] = None
    for win, g in df[df.status == "eligible"].groupby("window"):
        order = g.sort_values("priority", ascending=False).index
        n = int(cap.get(win, len(order)))
        for i, idx in enumerate(order):
            df.loc[idx, "rank_in_window"] = i + 1
            if i >= n:
                df.loc[idx, "status"] = "waitlist"
                df.loc[idx, "status_reason"] = f"over capacity ({n}) for window {win}"
    df.loc[df.status == "eligible", "status"] = "selected"
    a, b = zip(*[dial_window(s, e) for s, e in zip(df.window_start, df.window_end)])
    df["dial_from"] = [x.strftime("%H:%M") for x in a]
    df["dial_until"] = [x.strftime("%H:%M") for x in b]
    cols = ["retailer_id", "status", "window", "dial_from", "dial_until", "rank_in_window", "priority",
            "actionable_share", "overdue_value_share", "n_actionable_overdue", "monthly_value_inr", "segment", "lang",
            "distributor_id", "status_reason", "reason"]
    return df[cols].sort_values(["status", "window", "priority"], ascending=[True, True, False]).reset_index(drop=True)
