# A. Working prototype - walkthrough

**What it is.** An AI telecalling agent that calls (simulated) General Trade retailers, verifies the shop, talks in the
retailer's language, recommends from their own purchase history, checks distributor stock, captures quantities
(including colloquial and unit-ambiguous ones), offers at most one relevant cross-sell, reads back the full order with
the total, takes an explicit version-bound "yes", and writes a structured order record. Exceptions (callbacks,
complaints, discount requests, human hand-off, do-not-call, wrong person, prompt injection) have dedicated flows.

**How to run it.** Kaggle notebooks NB00a-NB08 (see `README.md`). Live demo: NB06 with `DEMO_MODE=True` opens a Gradio app
(browser mic -> Kaggle T4 GPUs). Plan B: upload recorded clips into the same box. Plan C: replay saved calls / text chat.

**Stack actually used** (from `config/model_registry.yaml`, decided by the NB00 smoke test): LLM None via
None (fallback None); ASR IndicConformer + faster-whisper; TTS Indic Parler-TTS with a fixed
speaker description, MMS-TTS fallback, phrase cache; Silero VAD.

**Evidence.**
- Golden-path calls with audio, transcript, order, tool trace and summary: CALL-20261120-R003-6091f3, CALL-20261120-R010-3c1e54, CALL-20261120-R022-553555.
- Latency: measured p50 **8 ms**, p95 **48 ms** per turn (text turns, n=18; ASR p50 0 ms, LLM NLU p50 0 ms, TTS first chunk p50 0 ms) - source: reports/turn_latency.csv (NB06, measured on Kaggle T4).
- Orders written: 3 (all validate against `order.schema.json`; replay of the same orders wrote nothing new).
- Evaluation: see `reports/scorecards/scorecard.md` (dev / held-out / red-team / real clips, every number labelled).

**Demo script (Hindi, R022 National Stores, Lucknow).** Agent opens with an AI disclosure and verifies shop + city ->
asks for two minutes -> quotes last quantities for the brand the retailer mentions -> retailer orders "500 ml ke 10 aur
200 ml ke 5" -> agent notes the low stock (11 units of Parachute 500 ml at D003) -> one Saffola cross-sell from history ->
read-back with total -> "haan confirm" -> order id. Note: R001 Sharma Traders (the Part D example) is do-not-call in the
data, so the agent refuses to dial it - shown as a feature.
