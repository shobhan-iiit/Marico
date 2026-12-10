"""NB01 acceptance tests: tool API, contracts, stock invariants, version-bound order creation."""
import datetime as dt
import json

import pytest

from marico_core.config import IST
from marico_core.contracts import CONTRACTS, errors, schema
from marico_core.factory import make_tools, shared_data
from marico_core.models import Confirmation, DraftLine, DraftOrder
from marico_core.tools import ToolError

CLOCK = lambda: dt.datetime(2026, 11, 20, 17, 5, tzinfo=IST)  # noqa: E731


@pytest.fixture()
def tools(tmp_path):
    return make_tools(tmp_path, clock=CLOCK)


def draft(version=1, lines=None, call_id="CALL-T-1", rid="R003"):
    lines = lines or [DraftLine(sku_id="P001", quantity_units=5, available_at_add=134)]
    return DraftOrder(call_id=call_id, retailer_id=rid, order_version=version, lines=lines, languages_used=["hi"])


def conf(version=1, call_id="CALL-T-1", status="CONFIRMED"):
    return Confirmation(status=status, call_id=call_id, readback_version=version,
                        confirmed_at_ist=CLOCK().isoformat(), retailer_utterance="haan confirm")


def test_contracts_are_valid_schemas():
    import jsonschema
    for c in CONTRACTS:
        s = schema(c)
        jsonschema.validators.validator_for(s).check_schema(s)


def test_lookup_by_contact_and_duplicate_names(tools):
    assert tools.lookup_retailer(contact_id="TEST-0022")["candidates"][0]["retailer_id"] == "R022"
    assert tools.lookup_retailer(contact_id="22")["status"] == "found"
    data = shared_data()
    dup = data.retailers.name[data.retailers.name.duplicated()].iloc[0]
    res = tools.lookup_retailer(name=dup)
    assert res["status"] == "ambiguous" and len(res["candidates"]) >= 2


def test_pre_verification_context_is_minimal(tools):
    ctx = tools.get_retailer_context("R022", verified=False)
    assert set(ctx) == {"retailer_id", "name", "city", "lang", "dnc"}
    full = tools.get_retailer_context("R022", verified=True)
    assert "history" in full and len(full["history"]) == 10


def test_catalog_returns_all_matches_never_picks_silently(tools):
    r = tools.search_catalog("parachute small bottle")
    assert r["status"] == "ambiguous" and {c["sku_id"] for c in r["candidates"]} == {"P002", "P004", "P005"}
    assert tools.search_catalog("parachute 500 ml")["candidates"][0]["sku_id"] == "P001"
    assert tools.search_catalog("saffola gold 5 litre")["candidates"][0]["sku_id"] == "P007"
    assert tools.search_catalog("masala oats")["candidates"][0]["sku_id"] == "P011"
    assert tools.search_catalog("सफोला गोल्ड 1 लीटर")["candidates"][0]["sku_id"] == "P006"
    assert tools.search_catalog("almond oil")["status"] == "unlisted"
    # focus context resolves an elliptical mention ("500 ml ke 15" after the agent mentioned P001/P002)
    r = tools.search_catalog("500 ml ke 15", focus=["P001", "P002"])
    assert r["status"] == "unique" and r["candidates"][0]["sku_id"] == "P001"


def test_stock_checks_and_reservations(tools):
    s = tools.check_stock("R022", "P001", call_id="A")
    assert s["available"] == 11 and s["status"] == "Low stock"
    assert tools.reserve_stock("A", "R022", "P001", 8)["ok"]
    assert tools.check_stock("R022", "P001", call_id="B")["available"] == 3        # other call sees reservation
    assert not tools.reserve_stock("B", "R022", "P001", 5)["ok"]
    v = tools.validate_line("R022", "P001", 50, call_id="A")
    assert not v["ok"] and "exceeds_stock" in v["issues"]
    oos = tools.validate_line("R006", "P012", 1)
    assert "out_of_stock" in oos["issues"]


def test_create_order_requires_version_bound_confirmation(tools):
    d = draft(version=2)
    with pytest.raises(ToolError):
        tools.create_order(d, conf(version=1))                  # stale read-back
    with pytest.raises(ToolError):
        tools.create_order(d, conf(version=2, status="NOT_CONFIRMED"))
    with pytest.raises(ToolError):
        tools.create_order(d, conf(version=2, call_id="OTHER"))
    tools.reserve_stock("CALL-T-1", "R003", "P001", 5)
    res = tools.create_order(d, conf(version=2))
    assert res["ok"] and not res["idempotent_replay"]
    o = res["order"]
    assert errors(o, "order") == []
    assert o["order_value_inr"] == 5 * 176 and o["price_basis"] == "Distributor_Billing_Price_INR"
    assert o["order_id"].startswith("ORD-20261120-R003-")
    again = tools.create_order(d, conf(version=2))               # idempotent replay
    assert again["idempotent_replay"] and again["order"]["order_id"] == o["order_id"]
    assert tools.check_stock("R003", "P001")["available"] == 134 - 5     # working copy decremented


def test_second_phase_stock_check(tools):
    d = draft(rid="R022", lines=[DraftLine(sku_id="P001", quantity_units=10, available_at_add=11)])
    tools.reserve_stock("OTHER", "R022", "P001", 5)          # another call grabbed stock meanwhile
    res = tools.create_order(d, conf())
    assert not res["ok"] and res["reason"] == "stock_changed"


def test_follow_ups_validate_and_dnc_blocks_callbacks(tools):
    cb = tools.create_callback("C1", "R003", "2026-11-20T17:00:00+05:30", "busy")
    assert cb["id"].startswith("CB-")
    tools.set_dnc("C1", "R003", "do not call again")
    assert tools.is_dnc("R003")
    with pytest.raises(ToolError):
        tools.create_callback("C1", "R003", "2026-11-21T17:00:00+05:30", "x")
    assert tools.store.rows("callbacks")[0]["id"] == cb["id"]
    c = tools.log_complaint("C1", "R003", "wrong_quantity", "kam aaya", sku_id="P001", expected_qty_from_record=6,
                            order_date_from_record="2026-10-29", received_qty_stated=4)
    assert c["status"] == "open"
    assert tools.escalate("C1", "R003", "complaint", "high")["priority"] == "high"
    assert tools.log_market_insight("C1", "R003", "competitor_activity", "Dabur scheme")["insight_type"]


def test_dnc_retailers_flagged(tools):
    for rid in ("R001", "R025", "R082"):
        assert tools.is_dnc(rid)
    assert not tools.is_dnc("R022")


def test_tool_trace_matches_contract(tools):
    tools.check_stock("R022", "P001")
    for t in tools.trace:
        json.dumps(t, default=str)
        assert errors(json.loads(json.dumps(t, default=str)), "tool_io") == []
