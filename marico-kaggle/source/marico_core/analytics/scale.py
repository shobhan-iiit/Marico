"""Capacity model for '5 lakh outlets called per day' - both readings (attempts vs connected conversations)."""
from __future__ import annotations

from typing import Dict, Optional

import pandas as pd

DEFAULTS = {"outlets": 500_000, "connect_rate": 0.60, "talk_min": 3.0, "window_minutes": 120, "burst": 1.3,
            "window_share": {"17:00-19:00": 0.40, "12:00-14:00": 0.29, "15:00-17:00": 0.19, "10:00-12:00": 0.12}}


def capacity(reading: str = "A", p: Optional[dict] = None, streams_per_gpu: Optional[float] = None) -> pd.DataFrame:
    p = {**DEFAULTS, **(p or {})}
    rows = []
    for win, share in p["window_share"].items():
        if reading == "A":
            attempts = p["outlets"] * share
            conv = attempts * p["connect_rate"]
        else:
            conv = p["outlets"] * share
            attempts = conv / p["connect_rate"]
        talk = conv * p["talk_min"]
        conc = talk / p["window_minutes"]
        row = {"window": win, "share": share, "attempts": round(attempts), "connected": round(conv),
               "talk_minutes": round(talk), "avg_concurrent": round(conc), "peak_concurrent": round(conc * p["burst"])}
        if streams_per_gpu:
            row["gpus_needed"] = -(-row["peak_concurrent"] // int(streams_per_gpu))
        rows.append(row)
    return pd.DataFrame(rows)


def provision(reading: str = "A", p: Optional[dict] = None) -> int:
    df = capacity(reading, p)
    return int(round(df.peak_concurrent.max(), -2) + 100)


def peak_shaving(p: Optional[dict] = None, move: float = 0.25) -> Dict[str, int]:
    """Move `move` of the 17-19h window into 15-17h (flexible windows / low-priority deferral)."""
    p = {**DEFAULTS, **(p or {})}
    ws = dict(p["window_share"])
    delta = ws["17:00-19:00"] * move
    ws["17:00-19:00"] -= delta
    ws["15:00-17:00"] += delta
    return {"before_A": int(capacity("A", p).peak_concurrent.max()),
            "after_A": int(capacity("A", {**p, "window_share": ws}).peak_concurrent.max())}
