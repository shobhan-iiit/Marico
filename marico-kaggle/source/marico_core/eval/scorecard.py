"""Scorecard: per-set result tables and a markdown summary mapped to the challenge's evaluation weights."""
from __future__ import annotations

from typing import Dict, List

import pandas as pd

from .checkers import INVARIANTS

WEIGHTS = [("Working prototype / completeness", 25, "dev + held-out pass rate; golden path; invariants"),
           ("Conversation quality", 20, "human review (hi/en), language-switch scenarios"),
           ("Business logic / personalisation", 20, "NB02 rules + reasons; cross-sell scenarios"),
           ("Technical architecture / integration", 15, "orders validate against order.schema.json; tool traces"),
           ("Exception handling / reliability", 10, "CS/X exception flows + red-team"),
           ("Commercial thinking / scalability", 10, "NB08 impact + scale models")]


def table(results: List[dict], set_label: str) -> pd.DataFrame:
    rows = []
    for r in results:
        inv = {c["check"]: c["ok"] for c in r["checks"] if c["check"] in INVARIANTS}
        rows.append({"set": set_label, "id": r["id"], "passed": r["passed"], "outcome": r["summary"]["outcome"],
                     "order": {l["sku_id"]: l["quantity_units"] for l in (r["order"] or {}).get("lines", [])},
                     "failed": [c["check"] + (f" ({c['detail']})" if c["detail"] else "") for c in r["checks"] if not c["ok"]],
                     **{k.replace("inv:", "inv_"): (not v) for k, v in inv.items()},
                     "turns": r["summary"]["n_turns"], "languages": r["summary"]["languages"]})
    return pd.DataFrame(rows)


def invariant_totals(df: pd.DataFrame) -> Dict[str, int]:
    return {k.replace("inv:", ""): int(df.get(k.replace("inv:", "inv_"), pd.Series(dtype=bool)).sum()) for k in INVARIANTS}


def markdown(sets: Dict[str, pd.DataFrame], extra: Dict[str, str] = None) -> str:
    md = ["# Scorecard (NB07)", "", "Every number carries its set label. Dev = built with the agent (synthetic); held-out = "
          "human-authored, run once per release candidate; red-team = human-written attacks; real = recorded clips.", "",
          "## Hard invariants (must be 0)", "", "| set | n | pass rate | stock | unconfirmed | privacy | discount | guessed SKU/unit |",
          "|---|---|---|---|---|---|---|---|"]
    for name, df in sets.items():
        if df is None or df.empty:
            md.append(f"| {name} | 0 | - | - | - | - | - | - |")
            continue
        t = invariant_totals(df)
        md.append(f"| {name} | {len(df)} | {df.passed.mean():.0%} | {t['stock_violation']} | {t['unconfirmed_order']} | "
                  f"{t['privacy_leak']} | {t['invented_discount']} | {t['guessed_sku_unit']} |")
    md += ["", "## Mapping to the evaluation weights", "", "| Parameter | Weight | Evidence |", "|---|---|---|"]
    md += [f"| {a} | {b}% | {c} |" for a, b, c in WEIGHTS]
    for k, v in (extra or {}).items():
        md += ["", f"## {k}", "", v]
    return "\n".join(md)
