# Demo runbook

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
