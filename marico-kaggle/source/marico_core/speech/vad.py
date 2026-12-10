"""Voice activity detection / endpointing. Silero VAD (CPU, pip `silero-vad`) with an energy fallback."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


class EnergyVAD:
    name = "energy"

    def __init__(self, frame_ms: int = 30, threshold_db: float = -40.0, min_speech_ms: int = 200, pad_ms: int = 150):
        self.frame_ms, self.th, self.min_speech, self.pad = frame_ms, threshold_db, min_speech_ms, pad_ms

    def segments(self, x: np.ndarray, sr: int = 16000) -> List[Tuple[int, int]]:
        f = int(sr * self.frame_ms / 1000)
        if len(x) < f:
            return []
        n = len(x) // f
        e = 10 * np.log10(np.mean(x[: n * f].reshape(n, f) ** 2, axis=1) + 1e-10)
        ref = max(np.percentile(e, 95), -60)
        active = e > max(self.th, ref - 30)
        segs, start = [], None
        for i, a in enumerate(active):
            if a and start is None:
                start = i
            if not a and start is not None:
                segs.append((start * f, i * f))
                start = None
        if start is not None:
            segs.append((start * f, n * f))
        pad = int(sr * self.pad / 1000)
        out = [(max(0, a - pad), min(len(x), b + pad)) for a, b in segs if (b - a) >= sr * self.min_speech / 1000]
        merged = []
        for a, b in out:
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        return merged


class SileroVAD:
    name = "silero"

    def __init__(self, threshold: float = 0.5):
        from silero_vad import get_speech_timestamps, load_silero_vad
        self.model = load_silero_vad()
        self._ts = get_speech_timestamps
        self.threshold = threshold

    def segments(self, x: np.ndarray, sr: int = 16000) -> List[Tuple[int, int]]:
        import torch
        ts = self._ts(torch.from_numpy(np.asarray(x, dtype=np.float32)), self.model, sampling_rate=sr,
                      threshold=self.threshold)
        return [(t["start"], t["end"]) for t in ts]


def make_vad():
    try:
        return SileroVAD()
    except Exception:
        return EnergyVAD()


def trim(x: np.ndarray, sr: int, vad) -> np.ndarray:
    segs = vad.segments(x, sr)
    if not segs:
        return x[:0]
    return x[segs[0][0]: segs[-1][1]]


def speech_seconds(x: np.ndarray, sr: int, vad) -> float:
    return sum(b - a for a, b in vad.segments(x, sr)) / sr
