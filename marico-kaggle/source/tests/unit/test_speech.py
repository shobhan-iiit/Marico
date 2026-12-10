"""NB05 (CPU part): text normalisation, telephony channel, VAD fallback, CER, phrase cache plumbing."""
import numpy as np

from marico_core.speech import telephony_sim
from marico_core.speech.metrics import cer, wer
from marico_core.speech.phrase_cache import PhraseCache, static_phrases
from marico_core.speech.stubs import StubTTS
from marico_core.speech.textnorm import en_words, hi_words, normalize_for_tts
from marico_core.speech.vad import EnergyVAD


def test_number_words():
    assert hi_words(15) == "पंद्रह" and hi_words(3820) == "तीन हज़ार आठ सौ बीस"
    assert en_words(3820) == "three thousand eight hundred twenty"


def test_tts_normalisation():
    t = normalize_for_tts("आपका ऑर्डर: Parachute 500 ml के 10 पीस। कुल रकम ₹1,760।", "hi")
    assert "पैराशूट" in t and "एक हज़ार सात सौ साठ रुपये" in t and "दस" in t and "Parachute" not in t
    assert "order number one" in normalize_for_tts("Your order ORD-20261120-R022-0001 is placed", "en")


def test_phone_channel_and_vad():
    sr = 16000
    t = np.arange(sr * 2) / sr
    x = np.concatenate([np.zeros(sr // 2), 0.5 * np.sin(2 * np.pi * 300 * t), np.zeros(sr // 2)]).astype(np.float32)
    y = telephony_sim.phone_channel(x, sr, snr_db=20)
    assert len(y) == len(x) and np.isfinite(y).all()
    segs = EnergyVAD().segments(x, sr)
    assert len(segs) == 1 and abs(segs[0][0] - sr // 2) < sr * 0.25


def test_cer_wer():
    assert cer("पैराशूट दस पीस", "पैराशूट दस पीस") == 0
    assert 0 < cer("parachute das piece", "parashoot das peace") < 0.5
    assert wer("a b c", "a x c") == 1 / 3


def test_phrase_cache_roundtrip(tmp_path):
    pc = PhraseCache(tmp_path / "phrase_cache")
    phr = static_phrases(["hi", "en"])
    assert len(phr["hi"]) > 15
    tts = StubTTS()
    for text in phr["hi"][:3]:
        a, sr = tts.synthesize(text, "hi")
        pc.put(text, "hi", a, "stub")
    pc.save_manifest()
    pc2 = PhraseCache(tmp_path / "phrase_cache")
    assert pc2.get(phr["hi"][0], "hi") is not None and pc2.get("not cached", "hi") is None
