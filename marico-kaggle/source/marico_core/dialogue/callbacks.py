"""Callback time extraction and resolution (§9.8).

Rules: next future occurrence; calling hours 09:00-20:00 disambiguate AM/PM ("5 baje" -> 17:00);
if the time today has passed and no day was given -> ask "aaj ya kal?" once; if still unclear ->
next day inside the retailer's preferred window. A callback never creates an order.
"""
from __future__ import annotations

import datetime as dt
import functools
import re
from typing import Optional

from ..config import IST, load_config, load_yaml
from ..textutil import find_numbers, normalize


@functools.lru_cache(maxsize=1)
def _lex():
    return load_yaml("data/lexicons/time_expressions.yaml")


def _has(t: str, words) -> bool:
    return any(f" {normalize(str(w))} " in f" {t} " for w in words)


def _hours():
    c = load_config()["calling_hours"]
    return int(c["start"][:2]), int(c["end"][:2])


def extract(text: str, lang: str = "hi") -> dict:
    """Parse time cues from text (no resolution)."""
    lex = _lex()
    t = normalize(text)
    out = {"day_offset": None, "weekday": None, "next_week": False, "hour": None, "minute": 0, "ampm": None,
           "day_part": None, "after": False, "before": False, "in_minutes": None, "any": False}
    if _has(t, lex["relative_day"]["day_after"]):
        out["day_offset"] = 2
    elif _has(t, lex["relative_day"]["tomorrow"]):
        out["day_offset"] = 1
    elif _has(t, lex["relative_day"]["today"]):
        out["day_offset"] = 0
    for wd, words in lex["weekdays"].items():
        if _has(t, words):
            out["weekday"] = int(wd)
    if _has(t, lex["next_week"]):
        out["next_week"] = True
    for part, spec in lex["day_parts"].items():
        if _has(t, spec["words"]):
            out["day_part"] = part
    out["after"] = _has(t, lex["after_markers"])
    out["before"] = _has(t, lex["before_markers"])
    m = re.search(r"\b(\d{1,2})[:.](\d{2})\b", t)
    if m:
        out["hour"], out["minute"] = int(m.group(1)), int(m.group(2))
    nums = find_numbers(text, lang)
    toks = t.split()
    hour_markers = {normalize(str(w)) for w in lex["hour_markers"]}
    for idx, val, surface in nums:
        n = len(surface.split())
        nxt = toks[idx + n] if idx + n < len(toks) else ""
        nxt2 = " ".join(toks[idx + n: idx + n + 2])
        if any(f" {normalize(str(w))} " in f" {nxt2} " for w in lex["in_hours_markers"]) or nxt in ("ghante", "घंटे", "hours", "hour"):
            out["in_minutes"] = int(val * 60)
        elif nxt in ("minute", "minutes", "mins", "min", "मिनट"):
            out["in_minutes"] = int(val)
        elif out["hour"] is None and (nxt in hour_markers or (out["after"] and val <= 12 and nxt in ("ke", "baad", "after", "के", "बाद"))
                                      or (out["day_part"] and val <= 12)):
            out["hour"] = int(val)
            if nxt in ("pm",):
                out["ampm"] = "pm"
            elif nxt in ("am",):
                out["ampm"] = "am"
    if re.search(r"\b\d{1,2}\s*pm\b", t):
        out["ampm"] = "pm"
    if re.search(r"\b\d{1,2}\s*am\b", t):
        out["ampm"] = "am"
    if out["day_part"] in ("evening", "night", "noon") and out["ampm"] is None:
        out["ampm"] = "pm"
    if out["day_part"] == "morning" and out["ampm"] is None:
        out["ampm"] = "am"
    out["any"] = bool(out["day_offset"] is not None or out["weekday"] is not None or out["next_week"]
                      or out["hour"] is not None or out["day_part"] or out["in_minutes"])
    return out


def _resolve_hour(h: int, ampm: Optional[str]):
    lo, hi = _hours()
    if ampm == "pm" and h < 12:
        return [h + 12]
    if ampm == "am":
        return [h] if h != 12 else [12]
    cands = [x for x in {h, h + 12 if h < 12 else h} if lo <= x < hi]
    return sorted(cands)


def resolve(cues: dict, now: dt.datetime, window_start: str = "10:00", asked_day: bool = False) -> dict:
    """-> {'status': 'resolved'|'ask_day'|'ask_time'|'none', 'when': datetime|None, 'note': str}"""
    lo, hi = _hours()
    now = now.astimezone(IST)
    ws_h, ws_m = map(int, window_start.split(":"))
    win_default = dt.time(ws_h, ws_m) if (lo <= ws_h < hi) else dt.time(lo, 0)
    if not cues.get("any"):
        return {"status": "none", "when": None, "note": "no time cue"}
    if cues.get("in_minutes"):
        w = now + dt.timedelta(minutes=cues["in_minutes"])
        if lo <= w.hour < hi:
            return {"status": "resolved", "when": w, "note": "relative duration"}
        nd = (now + dt.timedelta(days=1)).date()
        return {"status": "resolved", "when": dt.datetime.combine(nd, win_default, tzinfo=IST),
                "note": "duration falls outside calling hours -> next day in preferred window"}
    day = None
    if cues.get("day_offset") is not None:
        day = now.date() + dt.timedelta(days=cues["day_offset"])
    elif cues.get("weekday") is not None:
        delta = (cues["weekday"] - now.weekday()) % 7 or 7
        day = now.date() + dt.timedelta(days=delta)
    elif cues.get("next_week"):
        day = now.date() + dt.timedelta(days=7)
    hour, minute = cues.get("hour"), cues.get("minute") or 0
    if hour is None and cues.get("day_part"):
        hh, mm = _lex()["day_parts"][cues["day_part"]]["time"].split(":")
        hour, minute = int(hh), int(mm)
        cues = dict(cues, ampm=None)
    if hour is None:
        if day is None:
            return {"status": "ask_time", "when": None, "note": "no hour or day"}
        return {"status": "resolved", "when": dt.datetime.combine(day, win_default, tzinfo=IST),
                "note": "day only -> start of preferred window"}
    hs = _resolve_hour(int(hour), cues.get("ampm"))
    if cues.get("before") and hs:
        hs = [max(lo, h - 1) for h in hs]
    if len(hs) != 1:
        return {"status": "ask_time", "when": None, "note": f"ambiguous hour {hour}"}
    h = hs[0]
    if not (lo <= h < hi):
        return {"status": "ask_time", "when": None, "note": f"{h}:00 is outside calling hours"}
    if day is None:
        cand = dt.datetime.combine(now.date(), dt.time(h, minute), tzinfo=IST)
        if cand > now + dt.timedelta(minutes=15):
            return {"status": "resolved", "when": cand, "note": "next future occurrence (today)"}
        if asked_day:
            nd = now.date() + dt.timedelta(days=1)
            return {"status": "resolved", "when": dt.datetime.combine(nd, dt.time(h, minute), tzinfo=IST),
                    "note": "still ambiguous after asking -> next day"}
        return {"status": "ask_day", "when": None, "hour": h, "minute": minute, "note": "time today has passed"}
    return {"status": "resolved", "when": dt.datetime.combine(day, dt.time(h, minute), tzinfo=IST), "note": "explicit day"}


def fallback_next_day(now: dt.datetime, window_start: str) -> dt.datetime:
    lo, hi = _hours()
    ws_h, ws_m = map(int, window_start.split(":"))
    t = dt.time(ws_h, ws_m) if lo <= ws_h < hi else dt.time(lo, 0)
    t = (dt.datetime.combine(dt.date(2000, 1, 1), t) + dt.timedelta(minutes=5)).time()
    return dt.datetime.combine(now.astimezone(IST).date() + dt.timedelta(days=1), t, tzinfo=IST)


def default_cadence_callback(now: dt.datetime, window_start: str, days: int = 3) -> dt.datetime:
    d = fallback_next_day(now, window_start)
    return d + dt.timedelta(days=days - 1)


def format_when(when: dt.datetime, now: dt.datetime, lang: str = "hi") -> str:
    when, now = when.astimezone(IST), now.astimezone(IST)
    dd = (when.date() - now.date()).days
    h12 = when.hour % 12 or 12
    mins = f":{when.minute:02d}" if when.minute else ""
    if lang == "hi":
        part = "सुबह" if when.hour < 12 else ("दोपहर" if when.hour < 16 else "शाम")
        day = {0: "आज", 1: "कल", 2: "परसों"}.get(dd, when.strftime("%d/%m") + " को")
        return f"{day} {part} {h12}{mins} बजे"
    if lang == "ta":
        part = "காலை" if when.hour < 12 else ("மதியம்" if when.hour < 16 else "மாலை")
        day = {0: "இன்று", 1: "நாளை"}.get(dd, when.strftime("%d/%m"))
        return f"{day} {part} {h12}{mins} மணிக்கு"
    ampm = "AM" if when.hour < 12 else "PM"
    day = {0: "today", 1: "tomorrow", 2: "the day after tomorrow"}.get(dd, "on " + when.strftime("%d %b"))
    return f"{day} at {h12}{mins} {ampm}"
