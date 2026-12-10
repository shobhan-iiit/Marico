"""NB08 notebook cells: orders, follow-ups, measured latency, scale + impact models, diagrams, deliverables A-E."""
from nbkit import code, md

DELIVERABLE_CELLS = [
    code('''
for m in list(sys.modules):
    if m.startswith("marico_core"): del sys.modules[m]
import pandas as pd, numpy as np, yaml, zipfile
from marico_core.factory import shared_data
from marico_core.inventory import WorkingInventory
from marico_core.oms.order_writer import OrderWriter, flaky_transport
from marico_core.oms.validator import validate
from marico_core.analytics import scale, impact, diagrams
from marico_core.business import call_planner, crosssell, escalation
from marico_core.config import load_policy
data = shared_data(); inv = WorkingInventory(data)
DEL = WORK / "deliverables"; (DEL / "diagrams").mkdir(parents=True, exist_ok=True)
ART = WORK / "artifacts"; ORD = ART / "orders"; FU = ART / "follow_ups"
for p in (ORD, FU): shutil.rmtree(p, ignore_errors=True); p.mkdir(parents=True)
def out_of(nb_marker):
    """Locate an attached notebook output by a file it must contain."""
    return find_input(nb_marker)
NB06 = out_of("voice_agent_report.md"); NB07 = out_of("scorecard.md")
print("NB06 output:", NB06, "| NB07 output:", NB07)
REG = yaml.safe_load((REL / "config/model_registry.yaml").read_text()) or {}
'''),
    md("## Orders → schema-validated, idempotent writer (replay-safe, retries, dead-letter)"),
    code('''
orders = []
if NB07 is not None:
    for p in pathlib.Path(NB07).parent.rglob("artifacts/orders/orders.jsonl"):
        orders += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
if NB06 is not None:
    for p in pathlib.Path(NB06).parent.rglob("artifacts/calls/*/order.json"):
        o = json.loads(p.read_text(encoding="utf-8"))
        if o.get("order_id"): orders.append(o)
if not orders:
    print("no upstream orders attached - generating them from the dev scenarios (rule NLU) so the writer can be demonstrated")
    from marico_core.dialogue.testkit import load_scenarios, run_scenario
    for s in load_scenarios(REL / "tests/scenarios"):
        r = run_scenario(s, out_dir=WORK / "tmp_runs" / s["id"])
        if r["order"]: orders.append({**r["order"], "eval_set": "dev", "scenario": s["id"]})
    shutil.rmtree(WORK / "tmp_runs", ignore_errors=True)
clean = [{k: v for k, v in o.items() if k not in ("eval_set", "scenario")} for o in orders]
w = OrderWriter(ORD, data, transport=flaky_transport(0.3, seed=1))
res = [w.write(o)["status"] for o in clean]
replay = [w.write(o)["status"] for o in clean]               # second delivery of the same orders
errs = {o["order_id"]: validate(o, data) for o in clean}
print("first pass:", pd.Series(res).value_counts().to_dict(), "| replay:", pd.Series(replay).value_counts().to_dict(), "| stats:", w.stats)
assert all(not e for e in errs.values()), {k: v for k, v in errs.items() if v}
assert set(replay) <= {"replayed"}, "replay must be idempotent"
pd.read_csv(ORD / "orders.csv").head()
'''),
    code('''
# follow-ups (callbacks, complaints, escalations, DNC, insights) from NB07, else from the dev runs
n = 0
if NB07 is not None:
    for p in pathlib.Path(NB07).parent.rglob("artifacts/follow_ups/*.jsonl"):
        shutil.copy(p, FU / p.name); n += 1
if n == 0:
    from marico_core.dialogue.testkit import load_scenarios, run_scenario
    for s in load_scenarios(REL / "tests/scenarios"):
        r = run_scenario(s, out_dir=WORK / "tmp_runs" / s["id"])
        for k, fn in (("callbacks", "callbacks"), ("complaints", "complaints"), ("escalations", "escalations"),
                      ("dnc_events", "dnc_events"), ("insights", "market_insights")):
            for rec in r[k]:
                with open(FU / f"{fn}.jsonl", "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\\n")
    shutil.rmtree(WORK / "tmp_runs", ignore_errors=True)
print({p.name: sum(1 for _ in open(p)) for p in FU.glob("*.jsonl")})
'''),
    md("## Measured latency (never promised numbers)"),
    code('''
LAT = None
for cand in ([pathlib.Path(NB06).parent] if NB06 else []) + [IN]:
    hits = list(pathlib.Path(cand).rglob("turn_latency.csv"))
    if hits: LAT = pd.read_csv(hits[0]); break
if LAT is not None and len(LAT):
    AUD = LAT[(LAT["mode"] == "audio") & (LAT["asr_ms"] > 0)]
    A = AUD if len(AUD) else LAT
    measured = "measured on Kaggle T4, audio turns" if len(AUD) else "text-mode turns only - not a speech latency"
    LATENCY = {"source": f"reports/turn_latency.csv (NB06, {measured})", "mode": A["mode"].iloc[0], "n": len(A),
               "p50_ms": round(float(A.total_ms.quantile(.5))), "p95_ms": round(float(A.total_ms.quantile(.95))),
               "asr_p50": round(float(A.asr_ms.quantile(.5))), "nlu_p50": round(float(A.nlu_ms.quantile(.5))),
               "tts_first_p50": round(float(A.tts_first_chunk_ms.quantile(.5)))}
    if len(AUD):  # streams per GPU only from real speech turns; text-mode costs would overstate it badly
        gpu_s_turn = (AUD.asr_ms.median() + AUD.nlu_ms.median() + AUD.tts_ms.median()) / 1000
        turns_per_call = max(6, int(AUD.groupby("call_id").turn_no.max().median()))
        STREAMS_PER_GPU = max(1, int(180 / max(0.1, turns_per_call * gpu_s_turn) * 0.6))
    else:
        STREAMS_PER_GPU = None
else:
    LATENCY, STREAMS_PER_GPU = {"source": "pending measurement - attach NB06 output"}, None
LATENCY, STREAMS_PER_GPU
'''),
    md("## Scale (both readings of '5 lakh outlets called in a day') and business impact"),
    code('''
capA, capB = scale.capacity("A", streams_per_gpu=STREAMS_PER_GPU), scale.capacity("B", streams_per_gpu=STREAMS_PER_GPU)
prov = {"A": scale.provision("A"), "B": scale.provision("B")}; shave = scale.peak_shaving()
ws = impact.whitespace(data, inv); sheet = impact.scenario_sheet(data, inv); sens = impact.sensitivity(data, inv)
diagrams.architecture(DEL / "diagrams/architecture.png"); diagrams.call_flow(DEL / "diagrams/call_flow.png")
diagrams.scale(DEL / "diagrams/scale_prototype_vs_prod.png", capA, capB)
calls = call_planner.daily_call_list(data); cs = crosssell.eligibility_counts(data, inv)
sheet.T
'''),
    md("## Deliverables A–E and supporting documents"),
    code(r'''
def tbl(df, cols=None):
    df = df[cols] if cols else df
    return mdtable(df)
def rd(p):
    p = pathlib.Path(p) if p else None
    return p.read_text(encoding="utf-8") if p and p.exists() else ""
lat_line = (f"measured p50 **{LATENCY['p50_ms']} ms**, p95 **{LATENCY['p95_ms']} ms** per turn ({LATENCY['mode']} turns, n={LATENCY['n']}; "
            f"ASR p50 {LATENCY['asr_p50']} ms, LLM NLU p50 {LATENCY['nlu_p50']} ms, TTS first chunk p50 {LATENCY['tts_first_p50']} ms) - "
            f"source: {LATENCY['source']}") if "p50_ms" in LATENCY else "turn latency: **pending measurement** (attach NB06 output)"
llm = (REG.get("llm") or {}).get("default", {}); llm_fb = (REG.get("llm") or {}).get("fallback", {})
tiers = REG.get("language_tiers") or {}
scorecard_md = rd(next(pathlib.Path(NB07).parent.rglob("scorecard.md"), None)) if NB07 else ""
voice_md = rd(next(pathlib.Path(NB06).parent.rglob("voice_agent_report.md"), None)) if NB06 else ""
golden_calls = sorted(str(p.parent.name) for p in pathlib.Path(NB06).parent.rglob("artifacts/calls/*/summary.md")) if NB06 else []

DOCS = {}
DOCS["A_prototype_walkthrough.md"] = f"""# A. Working prototype - walkthrough

**What it is.** An AI telecalling agent that calls (simulated) General Trade retailers, verifies the shop, talks in the
retailer's language, recommends from their own purchase history, checks distributor stock, captures quantities
(including colloquial and unit-ambiguous ones), offers at most one relevant cross-sell, reads back the full order with
the total, takes an explicit version-bound "yes", and writes a structured order record. Exceptions (callbacks,
complaints, discount requests, human hand-off, do-not-call, wrong person, prompt injection) have dedicated flows.

**How to run it.** Kaggle notebooks NB00a-NB08 (see `README.md`). Live demo: NB06 with `DEMO_MODE=True` opens a Gradio app
(browser mic -> Kaggle T4 GPUs). Plan B: upload recorded clips into the same box. Plan C: replay saved calls / text chat.

**Stack actually used** (from `config/model_registry.yaml`, decided by the NB00 smoke test): LLM {llm.get('name')} via
{llm.get('serving')} (fallback {llm_fb.get('name')}); ASR IndicConformer + faster-whisper; TTS Indic Parler-TTS with a fixed
speaker description, MMS-TTS fallback, phrase cache; Silero VAD.

**Evidence.**
- Golden-path calls with audio, transcript, order, tool trace and summary: {', '.join(golden_calls) or 'see artifacts/calls/ (NB06)'}.
- Latency: {lat_line}.
- Orders written: {w.stats['written']} (all validate against `order.schema.json`; replay of the same orders wrote nothing new).
- Evaluation: see `reports/scorecards/scorecard.md` (dev / held-out / red-team / real clips, every number labelled).

**Demo script (Hindi, R022 National Stores, Lucknow).** Agent opens with an AI disclosure and verifies shop + city ->
asks for two minutes -> quotes last quantities for the brand the retailer mentions -> retailer orders "500 ml ke 10 aur
200 ml ke 5" -> agent notes the low stock (11 units of Parachute 500 ml at D003) -> one Saffola cross-sell from history ->
read-back with total -> "haan confirm" -> order id. Note: R001 Sharma Traders (the Part D example) is do-not-call in the
data, so the agent refuses to dial it - shown as a feature.
"""

DOCS["B_architecture_note.md"] = f"""# B. Product and technology architecture (concise note)

![architecture](diagrams/architecture.png)

## 1. Design in one paragraph
A **hybrid agent**: a deterministic dialogue manager owns every order decision (stock, price, quantity, confirmation);
language models handle only language - understanding noisy, code-mixed speech and phrasing replies. Facts (numbers,
SKUs, prices, stock, totals) never come from the LLM: they are rendered from templates or verified against tool outputs
by a fact checker. This makes the business rules provable invariants on free Kaggle T4 GPUs and removes the main failure
mode of LLM sales agents (hallucinated prices/quantities/discounts).

## 2. Components
| Layer | Prototype | Why |
|---|---|---|
| Voice interface | Gradio app, browser mic / uploaded audio; telephony channel simulated (8 kHz, mu-law, noise) in tests | Challenge requires simulated calling |
| VAD / endpointing | Silero VAD (CPU) | robust, tiny |
| Speech-to-text | IndicConformer-600M (22 Indic languages) + faster-whisper large-v3-turbo for English and language-ID | Indic accuracy + Hindi<->English switch detection |
| Language model | {llm.get('name')} (AWQ 4-bit) served by vLLM in an isolated process on GPU 1; fallback {llm_fb.get('name')} | fits a T4, JSON-schema constrained output |
| NLU | LLM JSON + rule parser with explicit arbitration (rule parser authoritative for quantities; ties are asked, never picked) | colloquial quantities, units, never guess |
| Conversation logic | phase machine, versioned order draft, verification gate, policy firewall, simulated clock | testable, auditable |
| Recommendation engine | transparent scoring rules: overdue value share, replenishment score, cross-sell types A-D | synthetic data cannot support a learned model |
| Text-to-speech | Indic Parler-TTS (fixed speaker per language) + phrase cache; MMS-TTS fallback | consistent voice, lower latency |
| Data integration | typed, logged tool API over SQLite/parquet built from the workbook; copy-on-write inventory | the LLM has no write access to anything |
| Order integration | schema-validated, idempotent writer -> orders.jsonl/csv (the payload an OMS endpoint would receive), retries, dead-letter | replay-safe |

## 3. Invariants enforced in code (all zero in evaluation)
S1 merged per-SKU quantities never exceed available minus others' reservations; S2 stock re-checked at confirmation;
S3 copy-on-write inventory per run; S4 an order needs a "yes" to the read-back of the *current* order version;
S5 ambiguous SKU / unit / quantity never enters an order; S6 billing price only - no code path can apply a discount.
Privacy: before the retailer confirms shop and city, the agent says nothing but the shop name and city.

## 4. Languages
Tier 1 Hindi + English (full voice, human-reviewed); Tier 2 Tamil, Gujarati, Marathi, Telugu, Kannada, Malayalam,
Bengali (text agent tested, voice where the smoke test passed, templates "native-review pending"); Tier 3 Odia,
Assamese (voice only if measured go, otherwise graceful fallback). Measured decisions:
{chr(10).join(f"- {l}: tier {t.get('tier')}, voice {t.get('voice')}, TTS {t.get('tts')}, ASR {t.get('asr')}, synthetic CER {t.get('cer_synthetic')}" for l, t in tiers.items()) or '- pending NB00/NB05'}

## 5. Performance (measured, not promised)
{lat_line}.

## 6. One turn, end to end
1. **Audio in** (16 kHz mono; 8 kHz telephony band in tests) -> Silero VAD trims silence and decides end-of-turn.
2. **ASR router**: for Hindi/English calls a quick Whisper language-ID pass detects a switch to English; Indic speech goes to
   IndicConformer in the expected language, English to faster-whisper. The transcript carries a confidence; below the
   threshold the agent asks the retailer to repeat - it never guesses - and after repeated failures offers a human callback.
3. **NLU**: the LLM returns JSON constrained to a schema (intents, items with catalogue ids, quantity, unit, yes/no, callback
   time, insight). The rule parser reads the same utterance. Arbitration: the rule parser wins on quantities; an LLM-only
   quantity is accepted only if the number is literally in the transcript; tied SKUs are always asked; security intents are
   the union of both readers.
4. **Dialogue manager**: phase handlers (verify -> consent -> needs -> order -> one cross-sell -> read-back -> confirm) and side
   flows (callback, complaint, human, DNC, wrong person, discount/credit/delivery questions, product Q&A, prompt injection,
   abuse) produce **dialogue acts with verified facts** and call typed tools (stock check, reservation, pricing, order,
   callback, complaint, escalation, DNC, market insight, security event). Every tool call is logged.
5. **NLG**: templates per act and language; for languages without templates the LLM translates the English rendering;
   optional paraphrase. Every LLM sentence must pass the fact checker (no new number, SKU, pack, price, promise or other
   retailer's name), otherwise the template is used.
6. **TTS**: sentence-level synthesis with a fixed speaker description per language, static phrases served from the phrase
   cache, MMS fallback; audio goes back to the retailer.

## 7. Why these choices (alternatives considered)
- *End-to-end LLM agent with tools* was rejected: on 4-bit 7B models it invents prices/discounts and loses order state; the
  hybrid design keeps conversational flexibility while making stock, price and confirmation rules testable code.
- *A learned recommender* was rejected for now: the synthetic history has no outcomes and no exploitable co-purchase
  structure; transparent rules with reason strings are safer and explainable, and become the baseline for learned models.
- *One big multilingual voice model* was rejected in favour of language tiers: quality in languages that cannot be validated
  is not claimed; Tier-3 languages fall back gracefully.
- *FastAPI / Kafka in the prototype* were not built: a schema-validated idempotent writer proves the integration contract.

## 8. Failure handling
LLM unavailable -> rule NLU + templates (the agent still works); ASR/TTS unavailable -> text mode; tool or OMS failure ->
apology, draft kept, high-priority callback escalation; stock changed between read-back and "yes" -> corrected read-back;
call drop -> draft saved as ABANDONED, never an order; vLLM install failure -> transformers fallback.

## 9. Safety, privacy, compliance (prototype stance)
AI disclosure in the first line and truthful answers to "are you a robot?"; do-not-call honoured at campaign selection and at
runtime (a DNC request cancels pending callbacks); no history before verification; no cross-retailer data; no discounts,
schemes, credit or delivery commitments; synthetic contacts and simulated calls only. Production obligations (recording
consent, DND/DLT, DPDP Act, model licences) need legal validation.

## 10. What changes at scale
See `B_scale_roadmap.md`: SIP/WebRTC media gateway with barge-in, autoscaled GPU pools per language group, streaming
ASR, distilled per-language NLU, stateless dialogue workers with Redis state, real-time DMS/ERP stock APIs, an async
idempotent order queue, and per-call observability with human QA sampling.
"""

DOCS["B_scale_roadmap.md"] = f"""# B. Roadmap to 5 lakh outlets called per day

![scale](diagrams/scale_prototype_vs_prod.png)

"5 lakh called in a day" is ambiguous, so both readings are modelled (parameters are placeholders for pilot data:
connect rate 60 %, 3 min talk time, burst factor 1.3, calling windows as in the data).

**Reading A - 500,000 call attempts** (~300,000 conversations). Provision ~**{prov['A']:,}** concurrent streams.

{tbl(capA)}

**Reading B - 500,000 connected conversations** (~833,000 attempts). Provision ~**{prov['B']:,}** concurrent streams.

{tbl(capB)}

**Peak shaving.** 40 % of retailers prefer 17-19 h. Moving a quarter of that window into 15-17 h (flexible windows,
low-priority calls earlier) cuts Reading-A peak streams from {shave['before_A']:,} to {shave['after_A']:,}.
GPUs needed = concurrent streams / measured streams per GPU
({'~' + str(STREAMS_PER_GPU) + ' streams per T4 estimated from the measured prototype turn costs - production GPUs and batching will differ' if STREAMS_PER_GPU else 'pending measurement'}).

## Production architecture changes
| Layer | Prototype | At scale |
|---|---|---|
| Telephony | simulated audio | cloud telephony / SIP trunks, compliant caller IDs, number pools, consented recording |
| Media | in-process | streaming media gateway (SIP/WebRTC), jitter buffers, true barge-in |
| ASR / TTS | notebook GPU | autoscaled GPU pools per language group, streaming ASR, phrase cache on CDN |
| LLM | one 4-bit model | vLLM/TensorRT-LLM cluster, prefix caching, small distilled per-language NLU, large model only for hard turns |
| Orchestration | Python loop | stateless dialogue workers + Redis state; campaign scheduler (windows, retries, capacity ranking) |
| Data | SQLite | real-time stock/price APIs (DMS/ERP), feature store, CRM/SFA sync |
| OMS | JSONL writer | async idempotent queue (Kafka/SQS), dead-letter handling, reconciliation |
| Reliability | - | multi-AZ; degrade voice -> SMS/WhatsApp order link -> human callback |
| Observability | logs | per-call traces, WER/latency dashboards, QA sampling, drift alarms |

## Rollout ladder
1. Pilot 500-1,000 outlets, Hindi + one South-Indian language, 100 % human shadow QA.
2. 10-25k outlets, 5 languages, real telephony + OMS, A/B against human telecallers.
3. 100k outlets, all 10 languages, multi-region.
4. 5 lakh/day with SLO-based autoscaling and cost-per-order guardrails.
Each step is gated on order accuracy, zero compliance incidents, conversion >= human baseline, complaint and opt-out rates.

## Scaling across markets
A **market adapter** isolates what varies by country: locale pack (languages, number words, honorifics, yes/no lexicons,
templates, voice), commercial pack (catalogue, units, currency, tax display, schemes), compliance pack (calling hours,
DNC registries, recording consent, AI disclosure, data residency), integration pack (telephony, DMS/OMS connectors) and
model pack (ASR/TTS/LLM per language - the tier idea per market). The dialogue manager and business logic are reused
unchanged; each market goes through the same smoke test -> pilot -> ladder path.
"""

pt = load_policy()
DOCS["C_business_logic.md"] = f"""# C. Business logic - how the agent decides

All weights are **priors**, not fitted values (the data has no outcome labels). Every decision carries a reason string.

## 1. When to call
Per SKU: cover days = 30 x last qty / avg monthly qty; ratio = days since last order / cover; value = avg monthly qty x billing price.
Per retailer: **overdue value share** (value of SKUs with ratio >= {pt['call_planner']['overdue_ratio']}) and **actionable share**
(same, restricted to SKUs in stock at the mapped distributor). Retailer-level "min days / frequency" was rejected: it mostly
re-encodes purchase frequency; the overdue share is nearly independent of frequency.
Hard eligibility: not do-not-call (R001, R025, R082 excluded); inside the preferred window (start+5 min to end-10 min, never
outside 09:00-20:00); no contact in the current cadence period; >= 3 actionable overdue SKUs and actionable/overdue >= 0.5
(otherwise defer and raise a distributor stock alert).
Priority = 0.45 actionable share + 0.25 value + 0.15 cadence readiness + 0.10 segment + 0.05 window fit. Because ~65 % of a
typical retailer's value is overdue, a threshold would select almost everyone, so the list is **capacity-ranked** per window.
Today's list: {calls.status.value_counts().to_dict()}.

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
preference + 0.20 label match + 0.20 stock health; offer the single best above {pt['cross_sell']['threshold']}; refusal is accepted
and never revisited; phrasing uses only data-backed facts. No peer co-purchase lift (it is not supported by the data).
Measured eligibility: {cs}.

## 5. When to escalate
{escalation.policy_table_markdown()}
"""

DOCS["D_business_impact.md"] = f"""# D. Business impact assessment

## KPI framework
| KPI | Definition | Agent lever |
|---|---|---|
| Retailer engagement | reach = contacted / due; repeat-contact rate | parallel calls inside preferred windows; honoured callbacks |
| Calling productivity | conversations per human-hour freed; share needing a human | routine reorders automated; humans handle escalations |
| Order conversion | orders / connected calls | due-based, capacity-ranked selection; in-stock-only offers; history prompts |
| Average order value | value per confirmed order | one relevant cross-sell; trade-up packs; right-sized quantities |
| Assortment penetration | SKUs bought / 20 (today {ws['penetration_now']:.0%}) | cross-sell into whitespace |
| Cost per order | (telephony + compute + QA + human fallback) / orders | phrase cache, small models, concurrency |

## Data-grounded opportunity (callable retailers)
- Whitespace: on average **{ws['avg_whitespace_skus']}** in-stock, never-bought SKUs of preferred brands per retailer.
- Overdue, in-stock replenishment value: **Rs {ws['overdue_value_total_inr']:,}** per month across the 97 callable retailers.

## Scenario sheet for 5 lakh outlets/day (all assumptions explicit; human baseline is an assumption, not a claim)
{tbl(sheet, ['scenario', 'connect_rate', 'conversion', 'cross_sell_accept', 'orders', 'aov_uplift_pct', 'cost_per_order_inr', 'human_cost_per_order_inr', 'penetration_uplift_pp', 'human_hours_freed'])}

Sensitivity (base case, +-20 %): cost per order is most sensitive to {sens.groupby('parameter').cost_per_order_inr.agg(lambda s: s.max() - s.min()).idxmax()}.

## Proof plan
Randomised holdout: agent vs human telecallers on matched retailers for 4-6 weeks. Primary metrics: conversion, AOV, cost per
order. Guardrails: complaint rate, opt-outs, order error rate. Nothing above is a measured uplift - it is a model to be replaced
by pilot data.
"""

DOCS["E_future_roadmap.md"] = """# E. From prototype to production

| Workstream | Required work |
|---|---|
| Speech quality | consented real retailer audio; fine-tune ASR on retail vocabulary, dialects and phone noise; native-speaker TTS QA per language; streaming + barge-in |
| LLM / NLU | replace synthetic test sets with real transcripts; distil a small multilingual NLU model; the NB07 suites become the regression harness |
| Learning | with real outcomes (reordered? returned? accepted cross-sell?) train propensity / quantity models and A/B them against the rule baseline; bandit-style offer testing |
| Data integration | real-time stock/price APIs, SFA/CRM/DMS/ERP connectors, retailer master hygiene (dedupe, owner names), approved scheme engine |
| Order flow | production OMS integration, idempotency, reconciliation, SMS/WhatsApp order confirmation |
| Telephony / infra | CPaaS contracts, SIP trunks, autoscaled GPU pools, observability, disaster recovery |
| Compliance / security | recording consent, telecom DND/DLT rules, DPDP Act obligations, model-licence review (MMS-TTS is non-commercial) - to be validated by legal |
| Operations | rep console for escalations/callbacks, QA sampling, language-ops team, incident runbooks |
| Expansion | market adapters, new categories, WhatsApp voice notes, proactive stock-out alerts to reps |
"""

DOCS["demo_runbook.md"] = f"""# Demo runbook

**Modes.** Plan A live mic (NB06 `DEMO_MODE=True`, Gradio share link) · Plan B upload recorded clips in the same box ·
Plan C replay `artifacts/calls/` + text chat with the same agent.

**T-60** check GPU quota (need ~3-4 h). **T-30** open NB06, GPU T4 x2, Internet on, inputs `marico-core` (core-v8),
`marico-models-llm`, `marico-models-speech` v2, `marico-test-audio` v2; set `DEMO_MODE=True`. **T-20** run all cells; open the
gradio.live URL; allow the microphone. **T-10** golden path (R022, Hindi) + one "Surprise me" draw; confirm the raw-ASR and
tool-trace panels are visible. Keep Plan B/C tabs ready and the screen recording from S10. **After** stop the session.

**Live ASR risk.** The UI always shows the raw ASR text, a correction box (typed text replays the turn through the same agent)
and a text fallback; low-confidence turns trigger "could you repeat?" - never a guess.

**Golden-path retailers.** R022 National Stores, Lucknow (Hindi; Parachute 500 ml has only 11 units at D003 - order <= 10 or demo
the stock flow) · R003 Friends Provisions, Delhi (Hindi) · R010 Patel Provisions, Chennai (Tamil) · R043 Sai Kirana Store, Delhi
(Saffola Gold out of stock at D005 -> OOS demo) · R001 Sharma Traders (DNC - agent refuses to dial).

**Explaining the logic live.** Keep the order-state and tool-trace panels visible and narrate decisions ("stock check shows 11
available, so the agent noted the limit"). Prepare a 90-second answer for each Deliverable C question.
"""
DOCS["assumptions.md"] = rd(REL / "docs/reports/assumptions.md") or rd(next(IN.rglob("assumptions.md"), None)) or "# Assumptions\n(see NB01)"
DOCS["known_limitations.md"] = f"""# Known limitations (honest list)

- All evaluation data is synthetic or self-recorded; no field calls. Dev-set numbers are built with the agent and are labelled dev.
- Native-speaker review exists only for Hindi and English; Tier-2/3 templates and LLM translations are "native-review pending".
- ASR CER on TTS round-trips is a plumbing check, not real-world accuracy; real-clip CER covers only the clips you recorded.
- The rule NLU is lexicon-based; unusual phrasings rely on the LLM path (and are asked back when ungrounded).
- No real telephony, barge-in or streaming ASR; turn-based audio only.
- Quantity suggestions are a heuristic (no next-order ground truth); cross-sell weights are priors.
- Box/carton conversions and delivery/credit/scheme answers are out of scope by design (asked or escalated).
- Callback times use a simulated clock; no dialler retries are executed.
- vLLM on T4 depends on the installed release; the transformers fallback is slower.
- Latency: {lat_line}.
"""
DOCS["model_cards_and_licences.md"] = f"""# Model cards and licences

| Component | Model | Licence / access | Notes |
|---|---|---|---|
| LLM (default) | {llm.get('name', 'Qwen2.5-7B-Instruct-AWQ')} | Apache-2.0 (Qwen2.5 7B) | AWQ 4-bit, fp16 compute (T4 has no bf16) |
| LLM (fallback) | {llm_fb.get('name', 'Qwen2.5-3B-Instruct-AWQ')} | Qwen research licence (3B) - check before commercial use | smaller, faster |
| ASR | ai4bharat/indic-conformer-600m-multilingual | MIT, gated (accept terms) | 22 Indic languages, CTC/RNNT |
| ASR / LID | faster-whisper large-v3-turbo (CTranslate2) | MIT | English + language ID |
| TTS | ai4bharat/indic-parler-tts | Apache-2.0, gated | fixed speaker description per language |
| TTS fallback | facebook/mms-tts-* | CC-BY-NC-4.0 (**non-commercial**) | prototype only |
| VAD | Silero VAD | MIT | CPU |

All retailer data is synthetic (Marico build-challenge workbook). No real contacts were called.
"""
for name, text in DOCS.items():
    (DEL / name).write_text(text, encoding="utf-8")
b_words = len(DOCS["B_architecture_note.md"].split())
print({k: len(v.split()) for k, v in DOCS.items()}); print("B note words:", b_words, "(~", round(b_words / 450, 1), "pages)")
assert 800 <= b_words <= 2200, "B note must stay concise (2-4 pages)"
'''),
    code(r'''
README = f"""# Marico AI telecalling agent - Kaggle build

Ten notebooks build and test a multilingual AI telecalling agent for Marico General Trade retailers (synthetic data, simulated calls).

| Step | Notebook | GPU | Publishes |
|---|---|---|---|
| S2 | 00a_prefetch_models | no | marico-models-llm, marico-models-speech |
| S3 | 00_day0_smoke_test | T4 x2 | (output read by NB01) |
| S4 | 01_data_audit_contracts_and_tools | no | marico-core v1 |
| S5 | 02_business_logic_engine | no | v2 |
| S6 | 03_dialogue_manager | no | v3 |
| S8 | 04_nlu_nlg_llm_layer | T4 x2 | v4 |
| S9 | 05_speech_stack | T4 x2 | v5 + speech v2 + test-audio v2 |
| S10 | 06_voice_agent_and_live_demo | T4 x2 | v6 (live demo: DEMO_MODE=True) |
| S11 | 07_evaluation_and_redteam | T4 x2 | v7 |
| S12 | 08_deliverables_oms_impact_scale | no | v8 (final) |

Datasets to attach per step and every expected file: `kaggle_run_guide.md`. Deliverables: `deliverables/` (A-E + runbook,
assumptions, limitations, model cards, diagrams). Orders: `artifacts/orders/orders.jsonl|csv`. Follow-ups: `artifacts/follow_ups/`.
Latency: {lat_line}.
"""
(WORK / "README.md").write_text(README, encoding="utf-8")
zp = WORK / "marico_submission_pack.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for base in (DEL, ORD, FU, REPORTS, REL / "docs"):
        for f in base.rglob("*"):
            if f.is_file(): z.write(f, f.relative_to(WORK))
    z.write(WORK / "README.md", "README.md")
    for nbdir in [p for p in (NB06, NB07) if p]:
        for f in pathlib.Path(nbdir).parent.rglob("*"):
            if f.is_file() and f.suffix in (".md", ".csv", ".jsonl", ".log", ".json") and "release" not in f.parts and f.stat().st_size < 5e6:
                z.write(f, "upstream/" + str(f.relative_to(pathlib.Path(nbdir).parent)))
print(zp, round(zp.stat().st_size / 1e6, 2), "MB")
'''),
]
