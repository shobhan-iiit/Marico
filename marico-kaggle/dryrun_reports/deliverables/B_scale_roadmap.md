# B. Roadmap to 5 lakh outlets called per day

![scale](diagrams/scale_prototype_vs_prod.png)

"5 lakh called in a day" is ambiguous, so both readings are modelled (parameters are placeholders for pilot data:
connect rate 60 %, 3 min talk time, burst factor 1.3, calling windows as in the data).

**Reading A - 500,000 call attempts** (~300,000 conversations). Provision ~**4,000** concurrent streams.

| window      |   share |   attempts |   connected |   talk_minutes |   avg_concurrent |   peak_concurrent |
|:------------|--------:|-----------:|------------:|---------------:|-----------------:|------------------:|
| 17:00-19:00 |    0.4  |     200000 |      120000 |         360000 |             3000 |              3900 |
| 12:00-14:00 |    0.29 |     145000 |       87000 |         261000 |             2175 |              2828 |
| 15:00-17:00 |    0.19 |      95000 |       57000 |         171000 |             1425 |              1852 |
| 10:00-12:00 |    0.12 |      60000 |       36000 |         108000 |              900 |              1170 |

**Reading B - 500,000 connected conversations** (~833,000 attempts). Provision ~**6,600** concurrent streams.

| window      |   share |   attempts |   connected |   talk_minutes |   avg_concurrent |   peak_concurrent |
|:------------|--------:|-----------:|------------:|---------------:|-----------------:|------------------:|
| 17:00-19:00 |    0.4  |     333333 |      200000 |         600000 |             5000 |              6500 |
| 12:00-14:00 |    0.29 |     241667 |      145000 |         435000 |             3625 |              4712 |
| 15:00-17:00 |    0.19 |     158333 |       95000 |         285000 |             2375 |              3088 |
| 10:00-12:00 |    0.12 |     100000 |       60000 |         180000 |             1500 |              1950 |

**Peak shaving.** 40 % of retailers prefer 17-19 h. Moving a quarter of that window into 15-17 h (flexible windows,
low-priority calls earlier) cuts Reading-A peak streams from 3,900 to 2,925.
GPUs needed = concurrent streams / measured streams per GPU
(pending measurement).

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
