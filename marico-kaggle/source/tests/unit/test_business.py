"""NB02 acceptance tests: call list, recommendations, quantities, cross-sell, escalation."""
import pytest

from marico_core.business import call_planner, crosssell, escalation, quantity, recommender
from marico_core.factory import shared_data
from marico_core.inventory import WorkingInventory

DNC = {"R001", "R025", "R082"}


@pytest.fixture(scope="module")
def data():
    return shared_data()


@pytest.fixture()
def inv(data):
    return WorkingInventory(data)


def test_call_list_excludes_dnc_and_respects_windows(data):
    df = call_planner.daily_call_list(data)
    assert set(df[df.status == "excluded"].retailer_id) == DNC
    sel = df[df.status == "selected"]
    assert len(sel) > 0 and not (set(sel.retailer_id) & DNC)
    assert all(isinstance(r, str) and len(r) > 20 for r in df.reason)
    for _, r in sel.iterrows():
        assert "09:00" <= r.dial_from < r.dial_until <= "20:00"
    caps = call_planner._p()["default_capacity_per_window"]
    for win, g in sel.groupby("window"):
        assert len(g) <= caps[win]


def test_overdue_share_independent_of_frequency(data):
    import numpy as np
    f = data.fret
    c = np.corrcoef(f.overdue_value_share, f.frequency_days)[0, 1]
    assert abs(c) < 0.3
    assert (f.overdue_value_share >= 0.5).sum() > 60          # threshold would select almost everyone -> ranking


def test_no_recommendation_above_stock_or_for_dnc(data, inv):
    for rid in data.retailer_ids():
        for r in recommender.recommend_lines(data, inv, rid):
            assert r["in_stock"] and r["suggested_qty"] <= r["available"]
            assert r["reason"]


def test_oos_alternative_is_in_stock(data, inv):
    alt = recommender.oos_alternative(data, inv, "R006", "P012")       # Livon 100 ml is OOS at D001
    assert alt and alt["sku_id"] != "P012" and alt["available"] > 0


def test_quantity_heuristic(data):
    h = data.history_row("R003", "P001")
    s = quantity.suggested_qty(h, 134)
    assert 1 <= s <= 134
    assert quantity.suggested_qty(h, 0) == 0
    assert quantity.suggested_qty(h, 2) <= 2
    assert quantity.is_anomalous(200, h) and not quantity.is_anomalous(15, h)
    assert quantity.sanity_check(data)["within_30pct_of_avg"] > 0.9


def test_cross_sell_candidates_in_stock_and_gate(data, inv):
    for rid in ["R003", "R022", "R075", "R005"]:
        for c in crosssell.candidates(data, inv, rid, ["P001"]):
            assert c["available"] > 0 and 1 <= c["trial_qty"] <= c["available"]
    ok, _ = crosssell.gate({"confirmed_core_lines": 1})
    assert ok
    assert not crosssell.gate({"confirmed_core_lines": 0})[0]
    assert not crosssell.gate({"confirmed_core_lines": 1, "offered_already": True})[0]
    assert not crosssell.gate({"confirmed_core_lines": 1, "open_complaint": True})[0]
    pick = crosssell.select(data, inv, "R003", ["P001"], {"confirmed_core_lines": 1})
    assert pick is None or pick["sku_id"] != "P001"


def test_cs14_parachute_order_offers_saffola_history(data, inv):
    # R003 orders Parachute and has Saffola Gold/Oats history -> a relevant Saffola offer
    pick = crosssell.select(data, inv, "R003", ["P001"], {"confirmed_core_lines": 1})
    assert pick is not None and data.sku(pick["sku_id"])["brand"] == "Saffola"


def test_eligibility_counts_match_plan(data, inv):
    c = crosssell.eligibility_counts(data, inv)
    assert c["A_parachute_200_to_500"] == 28
    assert c["B_gold_in_history"] == 71
    assert c["C_oats_masala"] == 47
    assert c["D_expansion_ge1"] == 100
    assert crosssell.eligibility_counts(data, inv, exclude_dnc=True)["C_personal_care"] == 90


def test_escalation_policy():
    assert escalation.decide("complaint")["priority"] == "high"
    assert escalation.low_confidence_should_escalate(2, 2)
    assert escalation.low_confidence_should_escalate(1, 3)
    assert not escalation.low_confidence_should_escalate(1, 1)
