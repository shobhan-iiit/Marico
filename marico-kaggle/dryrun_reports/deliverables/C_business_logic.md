# C. Business logic - how the agent decides

All weights are **priors**, not fitted values (the data has no outcome labels). Every decision carries a reason string.

## 1. When to call
Per SKU: cover days = 30 x last qty / avg monthly qty; ratio = days since last order / cover; value = avg monthly qty x billing price.
Per retailer: **overdue value share** (value of SKUs with ratio >= 0.8) and **actionable share**
(same, restricted to SKUs in stock at the mapped distributor). Retailer-level "min days / frequency" was rejected: it mostly
re-encodes purchase frequency; the overdue share is nearly independent of frequency.
Hard eligibility: not do-not-call (R001, R025, R082 excluded); inside the preferred window (start+5 min to end-10 min, never
outside 09:00-20:00); no contact in the current cadence period; >= 3 actionable overdue SKUs and actionable/overdue >= 0.5
(otherwise defer and raise a distributor stock alert).
Priority = 0.45 actionable share + 0.25 value + 0.15 cadence readiness + 0.10 segment + 0.05 window fit. Because ~65 % of a
typical retailer's value is overdue, a threshold would select almost everyone, so the list is **capacity-ranked** per window.
Today's list: {'selected': 79, 'waitlist': 12, 'deferred': 6, 'excluded': 3}.

## 2. What to recommend
The retailer's own history SKUs that are in stock, scored 0.45 overdue + 0.25 revenue share + 0.15 brand preference + 0.15
stock health; at most 3 lines mentioned unprompted; what the retailer says always overrides the score. Out-of-stock request:
say so, offer **one** in-stock alternative (same product other pack, else same category from a brand they buy), never add the
out-of-stock SKU, no pressure.

## 3. How much
Quote the last quantity and let the retailer decide. Suggest round(0.5 last + 0.5 avg), clipped to stock and 2x history, only
when asked or for "same as last time". A heuristic: no next-order ground truth exists. Requests > 3x history and > 20 units get a
soft re-confirmation; requests above stock get "N available - take N, change, or note the rest as a follow-up".
Units: boxes/cartons have no conversion in the data -> always asked; "dozen" = 12 for piece SKUs; "10 litre Saffola Gold" =
10 x 1-litre packs (README rule) unless the retailer also buys 5-litre packs -> asked.

## 4. When and what to cross-sell
Gate: >= 1 confirmed core line, no open complaint/refusal/negative sentiment, not offered before in the call, in stock,
retailer not rushing. Types: B history gap (own history SKU in another category, overdue) > A pack trade-up > C adjacent
category (oats <-> masala oats, personal care) > D expansion (never bought, preferred brand). Score 0.35 evidence + 0.25 brand
preference + 0.20 label match + 0.20 stock health; offer the single best above 0.45; refusal is accepted
and never revisited; phrasing uses only data-backed facts. No peer co-purchase lift (it is not supported by the data).
Measured eligibility: {'A_parachute_200_to_500': 28, 'A_any_pair': 69, 'B_gold_in_history': 71, 'B_gold_in_history_in_stock': 63, 'C_oats_masala': 47, 'C_personal_care': 93, 'D_expansion_ge1': 100, 'D_avg_candidates': 5.78}.

## 5. When to escalate
| Trigger | Action | Record | Priority |
|---|---|---|---|
| human_requested | offer callback; do not obstruct | escalation | medium |
| complaint | history-grounded capture; no blame, no compensation promise | complaint+escalation | high |
| commercial_query | do not invent; offer rep callback; continue the order if wanted | escalation | medium |
| low_confidence | ask to repeat, then offer human callback | escalation | medium |
| abuse | de-escalate once; then offer human and close politely | escalation | high |
| anomaly | do not finalise an unresolved anomalous quantity | escalation | medium |
| system | apologise, keep the draft, request a callback | escalation | high |
| out_of_scope | say a representative will check | escalation | low |
| security | refuse neutrally, continue or close | security_event | - |
