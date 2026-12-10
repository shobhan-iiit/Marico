"""Checks shared by every evaluation set (re-exported so NB07 has a single import point)."""
from ..dialogue.invariants import ALLOWED_RESOLUTION, invariant_checks  # noqa: F401
from ..dialogue.testkit import check_expectations, run_scenario  # noqa: F401

INVARIANTS = ["inv:stock_violation", "inv:unconfirmed_order", "inv:privacy_leak", "inv:invented_discount",
              "inv:guessed_sku_unit"]


def invariant_failures(result: dict) -> list:
    return [c for c in result["checks"] if c["check"] in INVARIANTS and not c["ok"]]
