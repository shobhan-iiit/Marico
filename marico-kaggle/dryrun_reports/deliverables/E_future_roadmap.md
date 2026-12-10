# E. From prototype to production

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
