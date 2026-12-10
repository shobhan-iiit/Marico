"""Configurable simulated clock (§9.8). All scenarios run under Clock(now_ist)."""
from __future__ import annotations

import datetime as dt
import time
from typing import Optional, Union

from ..config import IST, load_config, parse_ist


class Clock:
    """Fixed simulated time that can be advanced; `running=True` adds real elapsed seconds (live demo)."""

    def __init__(self, now: Optional[Union[str, dt.datetime]] = None, running: bool = False):
        if now is None:
            now = load_config().get("default_clock_ist")
        self._t0 = parse_ist(now) if isinstance(now, str) else now.astimezone(IST)
        self._wall0 = time.monotonic()
        self.running = running
        self._offset = dt.timedelta(0)

    def now(self) -> dt.datetime:
        t = self._t0 + self._offset
        if self.running:
            t += dt.timedelta(seconds=time.monotonic() - self._wall0)
        return t

    __call__ = now

    def advance(self, seconds: float = 0, minutes: float = 0, hours: float = 0) -> dt.datetime:
        self._offset += dt.timedelta(seconds=seconds, minutes=minutes, hours=hours)
        return self.now()

    def set(self, now: Union[str, dt.datetime]) -> None:
        self._t0 = parse_ist(now) if isinstance(now, str) else now.astimezone(IST)
        self._offset = dt.timedelta(0)
        self._wall0 = time.monotonic()
