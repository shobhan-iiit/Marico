"""Structured JSONL / CSV logging for calls and latency (imported as marico_core.orchestration.logging)."""
from __future__ import annotations

import csv
import json
import pathlib
import threading

_lock = threading.Lock()


def jsonl(path, obj) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with _lock, open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")


LATENCY_FIELDS = ["call_id", "turn_no", "mode", "lang", "audio_s", "vad_ms", "asr_ms", "nlu_ms", "dm_nlg_ms", "tts_ms",
                  "tts_first_chunk_ms", "total_ms", "asr_conf", "asr_engine", "llm_used", "tts_cache_hits"]


def latency_row(path, row: dict) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with _lock, open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LATENCY_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
