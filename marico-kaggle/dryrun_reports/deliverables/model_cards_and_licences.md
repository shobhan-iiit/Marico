# Model cards and licences

| Component | Model | Licence / access | Notes |
|---|---|---|---|
| LLM (default) | Qwen2.5-7B-Instruct-AWQ | Apache-2.0 (Qwen2.5 7B) | AWQ 4-bit, fp16 compute (T4 has no bf16) |
| LLM (fallback) | Qwen2.5-3B-Instruct-AWQ | Qwen research licence (3B) - check before commercial use | smaller, faster |
| ASR | ai4bharat/indic-conformer-600m-multilingual | MIT, gated (accept terms) | 22 Indic languages, CTC/RNNT |
| ASR / LID | faster-whisper large-v3-turbo (CTranslate2) | MIT | English + language ID |
| TTS | ai4bharat/indic-parler-tts | Apache-2.0, gated | fixed speaker description per language |
| TTS fallback | facebook/mms-tts-* | CC-BY-NC-4.0 (**non-commercial**) | prototype only |
| VAD | Silero VAD | MIT | CPU |

All retailer data is synthetic (Marico build-challenge workbook). No real contacts were called.
