"""NB03: quantity/unit parser, yes/no lexicon, callback time resolution, language ID."""
import datetime as dt

import pytest

from marico_core.catalog_search import CatalogSearch
from marico_core.config import IST
from marico_core.dialogue import callbacks
from marico_core.dialogue.confirm import classify
from marico_core.dialogue.quantity_parser import extract_items
from marico_core.factory import shared_data
from marico_core.nlu_nlg.lang_id import LanguageTracker, detect


@pytest.fixture(scope="module")
def cat():
    return CatalogSearch(shared_data())


def first(text, cat, lang="hi", focus=None):
    return extract_items(text, lang, cat, focus=focus)["items"][0]


def test_pack_size_is_not_quantity(cat):
    it = first("parachute 500 ml pandrah piece", cat)
    assert it["sku_id"] == "P001" and it["quantity"] == 15


def test_part_d_elliptical_multi_item(cat):
    out = extract_items("500 ml ke 15 aur 200 ml ke 10 de dijiye", "hi", cat, focus=["P001", "P002"])
    got = {i["sku_id"]: i["quantity"] for i in out["items"]}
    assert got == {"P001": 15, "P002": 10}


def test_devanagari_and_native_digits(cat):
    it = first("पैराशूट 500 ml के १५ पीस", cat)
    assert it["sku_id"] == "P001" and it["quantity"] == 15
    it = first("सफोला गोल्ड 1 लीटर दस पैक", cat)
    assert it["sku_id"] == "P006" and it["quantity"] == 10


def test_units_box_dozen_litre(cat):
    it = first("parachute 500 ml 2 box", cat)
    assert it["unit"] == "box" and it["quantity"] == 2
    it = first("set wet gel ek darjan", cat)
    assert it["unit"] == "dozen" and it["quantity"] == 1
    it = first("saffola gold 10 litre", cat)
    assert it["litres"] == 10 and set(it["sku_candidates"]) == {"P006", "P007"}


def test_vague_and_same_as_last(cat):
    assert first("parachute 500 ml pichhli baar se thoda zyada", cat)["vague"]
    assert first("parachute 500 ml same as last time", cat)["same_as_last"]


def test_verb_do_is_not_two(cat):
    it = first("parachute 500 ml bhej do", cat)
    assert it["quantity"] is None


def test_time_and_money_not_quantities(cat):
    out = extract_items("5 baje ke baad call karna", "hi", cat)
    assert out["bare_numbers"] == []


@pytest.mark.parametrize("text,want", [("haan confirm kar dijiye", "yes"), ("nahi", "no"), ("haan lekin 15 kar do", "hedged"),
                                       ("bhej do na", "yes"), ("koi baat nahi", "yes"), ("yes please", "yes"),
                                       ("हाँ ठीक है", "yes"), ("ஆமா", "yes"), ("ek minute", "hedged")])
def test_yes_no(text, want):
    lang = "ta" if text == "ஆமா" else "hi"
    assert classify(text, lang) == want


def at(h, m=0):
    return dt.datetime(2026, 11, 20, h, m, tzinfo=IST)


def test_callback_resolution_rules():
    r = callbacks.resolve(callbacks.extract("5 baje ke baad call karna"), at(11))
    assert r["status"] == "resolved" and r["when"].hour == 17 and r["when"].day == 20
    r = callbacks.resolve(callbacks.extract("5 baje ke baad call karna"), at(17, 12))
    assert r["status"] == "ask_day"
    r = callbacks.resolve(callbacks.extract("kal subah 11 baje"), at(11))
    assert r["when"].day == 21 and r["when"].hour == 11
    r = callbacks.resolve(callbacks.extract("call me after 5 pm"), at(10))
    assert r["when"].hour == 17
    r = callbacks.resolve(callbacks.extract("2 ghante baad"), at(12))
    assert r["when"].hour == 14
    r = callbacks.resolve(callbacks.extract("kal"), at(12), window_start="15:00")
    assert r["when"].day == 21 and r["when"].hour == 15
    assert callbacks.resolve(callbacks.extract("thoda baad"), at(12))["status"] in ("none", "ask_time")


def test_language_id_and_hysteresis():
    assert detect("Please send ten pieces of Parachute")[0] == "en"
    assert detect("haan bhai das piece bhej do")[0] == "hi"
    assert detect("ஆமா பத்து அனுப்புங்க", "ta")[0] == "ta"
    assert detect("हाँ भेज दो", "mr")[0] == "mr"
    lt = LanguageTracker("hi")
    assert lt.update("ok")[0] == "hi"                       # short turn does not switch
    assert lt.update("Can you please send ten pieces of the small one")[1] is True
    assert lt.update("Hindi mein baat karo")[0] == "hi"     # explicit request
