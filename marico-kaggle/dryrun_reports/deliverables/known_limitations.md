# Known limitations (honest list)

- All evaluation data is synthetic or self-recorded; no field calls. Dev-set numbers are built with the agent and are labelled dev.
- Native-speaker review exists only for Hindi and English; Tier-2/3 templates and LLM translations are "native-review pending".
- ASR CER on TTS round-trips is a plumbing check, not real-world accuracy; real-clip CER covers only the clips you recorded.
- The rule NLU is lexicon-based; unusual phrasings rely on the LLM path (and are asked back when ungrounded).
- No real telephony, barge-in or streaming ASR; turn-based audio only.
- Quantity suggestions are a heuristic (no next-order ground truth); cross-sell weights are priors.
- Box/carton conversions and delivery/credit/scheme answers are out of scope by design (asked or escalated).
- Callback times use a simulated clock; no dialler retries are executed.
- vLLM on T4 depends on the installed release; the transformers fallback is slower.
- Latency: measured p50 **8 ms**, p95 **48 ms** per turn (text turns, n=18; ASR p50 0 ms, LLM NLU p50 0 ms, TTS first chunk p50 0 ms) - source: reports/turn_latency.csv (NB06, measured on Kaggle T4).
