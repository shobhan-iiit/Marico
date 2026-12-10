"""Telephony-channel simulation for ASR tests: 8 kHz band, G.711 mu-law, additive noise at an SNR, reverb."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .audio_io import resample

MU = 255.0


def mu_law(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -1, 1)
    y = np.sign(x) * np.log1p(MU * np.abs(x)) / np.log1p(MU)
    q = np.round((y + 1) / 2 * 255) / 255 * 2 - 1                  # 8-bit quantisation
    return (np.sign(q) * (np.expm1(np.abs(q) * np.log1p(MU)) / MU)).astype(np.float32)


def band_limit(x: np.ndarray, sr: int) -> np.ndarray:
    try:
        from scipy.signal import butter, sosfilt
        sos = butter(4, [300, 3400], btype="band", fs=8000, output="sos")
        y = resample(x, sr, 8000)
        return sosfilt(sos, y).astype(np.float32)
    except Exception:
        return resample(x, sr, 8000)


def synth_noise(kind: str, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    if kind == "white":
        return w
    if kind in ("pink", "fan"):
        f = np.fft.rfft(w)
        f /= np.maximum(1, np.sqrt(np.arange(len(f))))
        y = np.fft.irfft(f, n).astype(np.float32)
        if kind == "fan":
            y += 0.3 * np.sin(2 * np.pi * 120 * np.arange(n) / 16000).astype(np.float32)
        return y
    if kind in ("babble", "cafe", "street"):
        y = np.zeros(n, dtype=np.float32)
        for k in range(6):                                     # crude babble: modulated band noise bursts
            env = (np.sin(2 * np.pi * rng.uniform(2, 6) * np.arange(n) / 16000 + rng.uniform(0, 6)) > 0.2)
            y += env.astype(np.float32) * np.convolve(rng.standard_normal(n), np.ones(8) / 8, "same").astype(np.float32)
        return y
    return w


def add_noise(x: np.ndarray, snr_db: float, noise: Optional[np.ndarray] = None, kind: str = "pink", seed: int = 0):
    if noise is None:
        noise = synth_noise(kind, len(x), seed)
    noise = np.resize(noise, len(x)).astype(np.float32)
    ps = float(np.mean(x ** 2)) + 1e-12
    pn = float(np.mean(noise ** 2)) + 1e-12
    return (x + noise * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))).astype(np.float32)


def reverb(x: np.ndarray, sr: int, rt60: float = 0.3, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(sr * rt60)
    ir = rng.standard_normal(n).astype(np.float32) * np.exp(-6.9 * np.arange(n) / n).astype(np.float32)
    ir[0] = 1.0
    y = np.convolve(x, ir * 0.3)[: len(x)]
    return (y / (np.max(np.abs(y)) + 1e-9) * np.max(np.abs(x))).astype(np.float32)


def phone_channel(x: np.ndarray, sr: int = 16000, snr_db: Optional[float] = 20, noise_kind: str = "babble",
                  rt60: Optional[float] = 0.25, seed: int = 0, out_sr: int = 16000) -> np.ndarray:
    y = x
    if rt60:
        y = reverb(y, sr, rt60, seed)
    if snr_db is not None:
        y = add_noise(y, snr_db, kind=noise_kind, seed=seed)
    y = band_limit(y, sr)
    y = mu_law(y)
    return resample(y, 8000, out_sr)
