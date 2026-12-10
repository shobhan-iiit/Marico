# B. Product and technology architecture (concise note)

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
| Language model | None (AWQ 4-bit) served by vLLM in an isolated process on GPU 1; fallback None | fits a T4, JSON-schema constrained output |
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
- pending NB00/NB05

## 5. Performance (measured, not promised)
measured p50 **8 ms**, p95 **48 ms** per turn (text turns, n=18; ASR p50 0 ms, LLM NLU p50 0 ms, TTS first chunk p50 0 ms) - source: reports/turn_latency.csv (NB06, measured on Kaggle T4).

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
