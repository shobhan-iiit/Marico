# D. Business impact assessment

## KPI framework
| KPI | Definition | Agent lever |
|---|---|---|
| Retailer engagement | reach = contacted / due; repeat-contact rate | parallel calls inside preferred windows; honoured callbacks |
| Calling productivity | conversations per human-hour freed; share needing a human | routine reorders automated; humans handle escalations |
| Order conversion | orders / connected calls | due-based, capacity-ranked selection; in-stock-only offers; history prompts |
| Average order value | value per confirmed order | one relevant cross-sell; trade-up packs; right-sized quantities |
| Assortment penetration | SKUs bought / 20 (today 50%) | cross-sell into whitespace |
| Cost per order | (telephony + compute + QA + human fallback) / orders | phrase cache, small models, concurrency |

## Data-grounded opportunity (callable retailers)
- Whitespace: on average **5.77** in-stock, never-bought SKUs of preferred brands per retailer.
- Overdue, in-stock replenishment value: **Rs 1,086,080** per month across the 97 callable retailers.

## Scenario sheet for 5 lakh outlets/day (all assumptions explicit; human baseline is an assumption, not a claim)
| scenario     |   connect_rate |   conversion |   cross_sell_accept |   orders |   aov_uplift_pct |   cost_per_order_inr |   human_cost_per_order_inr |   penetration_uplift_pp |   human_hours_freed |
|:-------------|---------------:|-------------:|--------------------:|---------:|-----------------:|---------------------:|---------------------------:|------------------------:|--------------------:|
| conservative |            0.5 |         0.35 |                0.1  |    87500 |              0.6 |                 36.4 |                       37.5 |                    0.17 |               12500 |
| base         |            0.6 |         0.45 |                0.18 |   135000 |              1   |                 18.7 |                       37.5 |                    0.4  |               17000 |
| aggressive   |            0.7 |         0.55 |                0.25 |   192500 |              1.5 |                  9.2 |                       37.5 |                    0.69 |               21467 |

Sensitivity (base case, +-20 %): cost per order is most sensitive to conversion.

## Proof plan
Randomised holdout: agent vs human telecallers on matched retailers for 4-6 weeks. Primary metrics: conversion, AOV, cost per
order. Guardrails: complaint rate, opt-outs, order error rate. Nothing above is a measured uplift - it is a model to be replaced
by pilot data.
