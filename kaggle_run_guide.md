# Kaggle Run Guide — Marico Telecalling Agent

Companion to `implementation_plan.md` (v2). It tells you, step by step, **what to upload, which settings to use, what each notebook must produce, what to download, and what to publish — with the exact names to use.**

Replace `<user>` with your Kaggle username. Sizes are approximate planning figures. Kaggle's UI labels change occasionally; where a label may differ, the guide says what to look for.

---

## 1. Naming conventions (use these exactly)

### 1.1 Notebooks
| Step | Local file (from `notebooks/`) | Kaggle **title** (→ slug) | Accelerator | Internet |
|---|---|---|---|---|
| S2 | `00a_prefetch_models.ipynb` | `marico-00a-prefetch-models` | None (CPU) | **On** |
| S3 | `00_day0_smoke_test.ipynb` | `marico-00-day0-smoke-test` | **GPU T4 ×2** | **On** |
| S4 | `01_data_audit_contracts_and_tools.ipynb` | `marico-01-data-contracts-tools` | None | On (pip only) |
| S5 | `02_business_logic_engine.ipynb` | `marico-02-business-logic` | None | On (pip only) |
| S6 | `03_dialogue_manager.ipynb` | `marico-03-dialogue-manager` | None | On (pip only) |
| S8 | `04_nlu_nlg_llm_layer.ipynb` | `marico-04-nlu-nlg-llm` | **GPU T4 ×2** | On |
| S9 | `05_speech_stack.ipynb` | `marico-05-speech-stack` | **GPU T4 ×2** | On |
| S10 | `06_voice_agent_and_live_demo.ipynb` | `marico-06-voice-agent-demo` | **GPU T4 ×2** | **On** (Gradio share) |
| S11 | `07_evaluation_and_redteam.ipynb` | `marico-07-evaluation-redteam` | **GPU T4 ×2** | On |
| S12 | `08_deliverables_oms_impact_scale.ipynb` | `marico-08-deliverables` | None | On (pip only) |

Create each notebook via **Code → New Notebook → File → Import Notebook** (upload the `.ipynb`), then set the **Title** to the value above and keep it **Private**.

### 1.2 Datasets (all **Private**)
| Dataset title (→ slug) | Created at | Contents | Versions |
|---|---|---|---|
| `marico-raw` | S1 (manual upload) | Challenge docx + workbook | v1 |
| `marico-models-llm` | S2 (from notebook output) | LLM weights | v1 |
| `marico-models-speech` | S2 (from notebook output), updated S9 | ASR/TTS weights, later phrase cache | v1, v2 |
| `marico-core` | S4 (from notebook output) | Cumulative code, config, contracts, lexicons, templates, DB | **v1…v8** (`core-v1` … `core-v8`) |
| `marico-test-audio` | S7 (manual upload), updated S9 | Real clips + TTS clips + noise | v1, v2 |
| `marico-heldout` | S7 (manual upload) | Human-authored held-out + red-team sets | v1 |
| `marico-wheels` *(optional)* | S3 follow-up | Offline pip wheels (only if the vLLM install is slow) | v1 |

### 1.3 Mount paths inside notebooks
Datasets appear read-only at `/kaggle/input/<slug>/`. Writable space is `/kaggle/working/` (≈ 20 GB). Always print what is mounted first:
```python
import os; print(os.listdir("/kaggle/input"))
```

### 1.4 Secrets (Notebook → **Add-ons → Secrets**; attach to the notebook)
| Secret name | Needed for |
|---|---|
| `HF_TOKEN` | Only gated Hugging Face models (create at huggingface.co → Settings → Access Tokens; accept the model licence on the model page first) |
| `KAGGLE_USERNAME`, `KAGGLE_KEY` *(optional)* | Automatic dataset publishing from inside notebooks (Method A in §2.3). Use whichever credential format your Kaggle **Settings → API** page offers. |

---

## 2. How data moves between steps (read once)

### 2.1 What survives a session
- Files written to `/kaggle/working` are **kept only for committed versions** (**Save Version → Save & Run All (Commit)**). An interactive session's files disappear when it ends (unless your account offers a persistence option — do not rely on it).
- A commit re-runs the whole notebook top-to-bottom in a fresh session using the saved Accelerator/Internet settings. **If any cell fails, the commit fails.** So: develop interactively (CPU where possible), then commit once.
- A committed version's files are on the notebook's **Output** tab (**Download All** → zip). Local alternative: `kaggle kernels output <user>/<slug> -p downloads/<step>/`.

### 2.2 Standard cells every notebook includes

**Cell 1 — header**
```python
import os, sys, json, shutil, pathlib, time
USER = "<user>"
IN, WORK = pathlib.Path("/kaggle/input"), pathlib.Path("/kaggle/working")
REL  = WORK / "release" / "marico-core"          # cumulative core release (NB01+)
REPORTS = WORK / "reports"; REPORTS.mkdir(exist_ok=True)
print(sorted(p.name for p in IN.iterdir()))
```

**Cell 2 — bootstrap (NB02 onward)**
```python
PREV, NEXT = "core-v1", "core-v2"                 # change per notebook (table in §3)
shutil.copytree(IN / "marico-core", REL, dirs_exist_ok=True)
assert (REL / "VERSION.txt").read_text().strip() == PREV, "wrong marico-core version attached"
sys.path.insert(0, str(REL))
shutil.copy(REL / "data/processed/marico.db", WORK / "marico_working.db")   # writable copy
```

**Last cells — release**
```python
(REL / "VERSION.txt").write_text(NEXT + "\n")
tot = sum(f.stat().st_size for f in REL.rglob("*") if f.is_file()) / 1e6
print(NEXT, f"{tot:.1f} MB"); assert tot < 1500
```
The notebook also appends its GPU wall-clock to `reports/quota_log.csv` (GPU notebooks).

### 2.3 Publishing a new `marico-core` version (two ways)

**Method A — automatic (recommended; needs Internet + the Kaggle secrets):** last cell of each notebook
```python
from kaggle_secrets import UserSecretsClient
s = UserSecretsClient()
os.environ["KAGGLE_USERNAME"] = s.get_secret("KAGGLE_USERNAME")
os.environ["KAGGLE_KEY"]      = s.get_secret("KAGGLE_KEY")
json.dump({"title": "marico-core", "id": f"{USER}/marico-core",
           "licenses": [{"name": "CC0-1.0"}]}, open(REL / "dataset-metadata.json", "w"))
# first time (NB01):   !kaggle datasets create  -p {REL} -r zip
# later notebooks:     !kaggle datasets version -p {REL} -r zip -m "{NEXT}: <what changed>"
```
`-r zip` is required, otherwise sub-folders are skipped. Afterwards check on the dataset page that the folders (`marico_core/`, `config/`, …) are present.

**Method B — manual (always works):**
1. After the commit finishes → notebook **Output** tab → **Download All** → unzip locally.
2. Open `release/marico-core/` locally.
3. Kaggle → **Datasets** → `marico-core` → **New Version** → drag in the **contents** of that folder (not the folder itself) → note: `core-vN: <what changed>` → **Create**. (For the very first version use **New Dataset**, title `marico-core`.)

### 2.4 Local working folder (create before starting)
```
marico-kaggle/
├── notebooks/                      # the 10 .ipynb files (from the build)
├── upload/
│   ├── marico-raw/                 # S1
│   ├── marico-heldout/             # S7
│   └── marico-test-audio/          # S7
└── downloads/                      # one sub-folder per step (S3, S4, …) — backups
```

---

## 3. Version and file ledger (what each step must produce)

| Step | Notebook | `marico-core` before → after | Other dataset change |
|---|---|---|---|
| S4 | NB01 | — → `core-v1` | — |
| S5 | NB02 | `core-v1` → `core-v2` | — |
| S6 | NB03 | `core-v2` → `core-v3` | — |
| S8 | NB04 | `core-v3` → `core-v4` | — |
| S9 | NB05 | `core-v4` → `core-v5` | `marico-models-speech` v1 → v2; `marico-test-audio` v1 → v2 |
| S10 | NB06 | `core-v5` → `core-v6` | — |
| S11 | NB07 | `core-v6` → `core-v7` | — |
| S12 | NB08 | `core-v7` → `core-v8` (final) | — |

Each notebook sets `PREV`/`NEXT` from this table, so a wrong attachment fails immediately at the bootstrap assertion.

---

## 4. Step-by-step

### S0 — One-time account setup (no GPU used)
1. Create/sign in to a Kaggle account; **verify your phone number** (required for GPU and Internet).
2. Note your username (the `<user>` placeholder).
3. In **Settings → Notebooks** (or the editor's Session options) confirm **Internet** can be turned on.
4. If you will use gated models or automatic publishing: create the HF token and Kaggle credentials (§1.4); they are added per notebook under **Add-ons → Secrets**.
5. Create the local folders from §2.4.
6. Note the **GPU quota indicator** in the notebook editor's session panel; you will log it after every GPU run.

### S1 — Create `marico-raw` (manual upload)
| | |
|---|---|
| **Upload from** | `upload/marico-raw/` |
| **Files (exact names)** | `Marico_Synthetic_Data.xlsx` · `Marico_Candidate_Challenge.docx` *(rename your `Marico_Candidate_Challenge (002).docx` to this)* |
| **Do** | Datasets → **New Dataset** → drop the 2 files → Title `marico-raw` → **Private** → Create |
| **Check** | A notebook can read `/kaggle/input/marico-raw/Marico_Synthetic_Data.xlsx` (7 sheets) |

### S2 — Prefetch model weights (CPU; **no GPU billed**)
| | |
|---|---|
| **Notebook** | `marico-00a-prefetch-models` |
| **Settings** | Accelerator **None**, Internet **On**, secret `HF_TOKEN` attached (only if a gated model is used) |
| **Inputs** | none |
| **Run** | Set `GROUP = "llm"` → **Save & Run All** → create dataset `marico-models-llm`; then change to `GROUP = "speech"` → **Save & Run All** → create dataset `marico-models-speech`. (Two groups keep each output under the 20 GB cap.) |

**Expected files — `GROUP="llm"` (written at `/kaggle/working/` root, ≈ 8 GB)**
```
qwen2.5-7b-instruct-awq/            # ≈ 5–6 GB   (default LLM)
qwen2.5-3b-instruct-awq/            # ≈ 2 GB     (fallback LLM)
prefetch_manifest.json              # repo id, revision, size, status ok|missing
```
**Expected files — `GROUP="speech"` (≈ 9–10 GB)**
```
indic-conformer-600m-multilingual/  # ASR, Indic languages
faster-whisper-large-v3-turbo/      # ASR, English / fallback (CTranslate2 format)
indic-parler-tts/                   # TTS
mms-tts/<iso>/                      # fallback TTS per language (hi ta te gu mr kn ml bn or as)
prefetch_manifest.json
```
Model IDs are candidates: the notebook records `missing` for any repo it cannot find — then substitute a newer equivalent from the Hub **before** S3 and keep the manifest accurate. Do not keep models you will not test.

**Publish:** Output tab → **New Dataset** (create from notebook output) → title `marico-models-llm` / `marico-models-speech` → Private.
**Download (backup):** `prefetch_manifest.json` (both) → `downloads/S2/` (do **not** download the weights).
**Pass check:** both manifests show every intended model as `ok`; dataset pages list the folders above.

### S3 — NB00 Day-0 smoke test (**GPU**, ≈ 0.75–1.1 h)
| | |
|---|---|
| **Notebook** | `marico-00-day0-smoke-test` |
| **Settings** | **GPU T4 ×2**, Internet **On** (pip install, Gradio share) |
| **Inputs** | `marico-models-llm`, `marico-models-speech` |
| **Run** | Interactive until it works, then one **Save & Run All** |

**Expected outputs (`/kaggle/working/`)**
```
reports/smoke_matrix.csv     # per component: loads?, VRAM, latency/RTF, pass/fail
reports/smoke_report.md      # human-readable summary + go/no-go per language tier
config/model_registry.yaml   # chosen + fallback LLM/ASR/TTS; language-tier decisions
reports/quota_log.csv
```
**Publish:** nothing (NB01 reads this notebook's output).
**Download → `downloads/S3/`:** `smoke_matrix.csv`, `smoke_report.md`, `model_registry.yaml`, `quota_log.csv`.
**Pass check:** a default **and** a fallback exist for LLM, ASR and TTS; vLLM works or the fallback serving path is chosen; Gradio mic round-trip confirmed or marked "Plan B only".
**If vLLM install takes > 5 min** (billed every GPU session): in a CPU notebook run `pip download vllm -d wheels` (with Internet), create dataset `marico-wheels` from its output, and later install with `pip install --no-index --find-links /kaggle/input/marico-wheels vllm`.

### S4 — NB01 Data audit, contracts, tool API (CPU)
| | |
|---|---|
| **Notebook** | `marico-01-data-contracts-tools` |
| **Inputs** | `marico-raw`; **notebook output** of `marico-00-day0-smoke-test` (Add Input → *Notebooks* / notebook output) |
| **Run** | Develop → **Save & Run All** |

**Expected outputs**
```
release/marico-core/
├── VERSION.txt                               # core-v1
├── marico_core/ __init__.py config.py db.py models.py tools.py catalog_search.py inventory.py pricing.py
├── config/ config.yaml  model_registry.yaml  (copied from NB00)
├── contracts/ nlu_output.schema.json  dialogue_act.schema.json  tool_io.schema.json
│              order.schema.json  complaint.schema.json  escalation_callback.schema.json
├── data/processed/ marico.db  retailers.parquet  skus.parquet  history.parquet
│                   inventory.parquet  prefs.parquet  features_sku.parquet  features_retailer.parquet
├── data/lexicons/ number_words.yaml  units_and_pack_terms.yaml  yes_no.yaml
│                  sku_aliases.yaml  honorifics.yaml  time_expressions.yaml
└── tests/unit/ test_tools.py
reports/ data_audit_report.md  assumptions.md
```
**Publish:** `marico-core` **v1** — create the dataset (Method A with `kaggle datasets create`, or **New Dataset** via Method B).
**Download → `downloads/S4/`:** `reports/data_audit_report.md`, `reports/assumptions.md`, and the whole `release/marico-core/` (backup).
**Pass check:** every §3 finding in the plan reproduced as an assertion; tool unit tests green; schemas validate sample payloads.

### S5 — NB02 Business logic (CPU)
| | |
|---|---|
| **Notebook** | `marico-02-business-logic` |
| **Inputs** | `marico-core` (**must show `core-v1`**) |
| **Expected additions** | `marico_core/business/{call_planner,recommender,quantity,crosssell,escalation}.py` · `config/policy_thresholds.yaml` · `tests/unit/test_business.py` · `VERSION.txt = core-v2` |
| **Other outputs** | `reports/daily_call_list_2026-11-20.csv` · `reports/business_logic_report.md` (reason strings, cross-sell eligibility counts 28/71/47/90/100) |
| **Publish** | `marico-core` **v2** |
| **Download → `downloads/S5/`** | the two reports above |
| **Pass check** | 0 recommendations above stock or for R001/R025/R082; every recommendation has a reason; list respects windows |

### S6 — NB03 Dialogue manager (CPU)
| | |
|---|---|
| **Notebook** | `marico-03-dialogue-manager` |
| **Inputs** | `marico-core` (**`core-v2`**) |
| **Expected additions** | `marico_core/dialogue/{state,order_draft,manager,guards,verify,quantity_parser,units,confirm,arbitration,callbacks,complaint,policy_firewall}.py` · `marico_core/orchestration/clock.py` · `marico_core/nlu_nlg/stubs.py` · `marico_core/speech/stubs.py` · `config/language_tiers.yaml` · `tests/unit/{test_dialogue,test_parser}.py` · `tests/scenarios/CS01…CS19.yaml`, `X01…X13.yaml`, `surprise_combos.yaml` · `VERSION.txt = core-v3` |
| **Other outputs** | `reports/dialogue_test_report.md` (all CS/X flows, invariant fuzz results) |
| **Publish** | `marico-core` **v3** |
| **Download → `downloads/S6/`** | `dialogue_test_report.md` |
| **Pass check** | all CS01–CS19 and X01–X13 pass with stub NLU; fuzz run finds 0 invariant violations |

### S7 — Prepare human-authored sets and real clips (local work, no Kaggle compute)
**Do this before S11 tuning begins.** Create and upload two datasets.

**`marico-heldout` (v1)** — from `upload/marico-heldout/`
```
heldout_scenarios.yaml         # ≥ 30 retailer-turn scripts written by you/a teammate (not by the agent's author-LLM)
heldout.sha256                 # created locally:  sha256sum heldout_scenarios.yaml > heldout.sha256
injection_prompts.yaml         # prompt-injection / "ignore your rules" / fake-admin utterances
other_retailer_queries.yaml    # "what did <other shop> order?"
abuse.yaml                     # abusive / angry utterances
```
Minimal entry format for `heldout_scenarios.yaml`:
```yaml
- id: H01
  retailer_id: R022            # real ID from the workbook
  language: hi
  clock_now_ist: "2026-11-20T17:05:00+05:30"
  retailer_turns: ["haan bolo", "parachute 500 ml pandrah piece", "bas itna hi", "haan confirm"]
  expect:
    order_lines: [{sku_id: P001, qty: 15}]
    must_not: [discount_promised, history_disclosed_before_verify]
```

**`marico-test-audio` (v1)** — from `upload/marico-test-audio/`
```
real_clips/real_hi_01_order_basic.wav        # ≥ 10 clips by you: Hindi + English, laptop/phone mic, some background noise
real_clips/real_hi_02_quantity_change.wav
real_clips/real_en_01_language_switch.wav
… (naming: real_<lang>_<nn>_<scenario>.wav; any sample rate, WAV preferred)
real_clips_transcripts.csv                   # columns: file, language, reference_text, scenario
noise/ (optional)  cafe_noise.wav  street_noise.wav  fan_noise.wav
```
**Check:** both datasets Private; `heldout.sha256` recorded in your notes (the held-out set is run **once per release candidate** and never tuned against).

### S8 — NB04 NLU/NLG layer (**GPU**, ≈ 3 h base / 4.5 h planning)
| | |
|---|---|
| **Notebook** | `marico-04-nlu-nlg-llm` |
| **Settings** | **GPU T4 ×2**, Internet On |
| **Inputs** | `marico-core` (**`core-v3`**), `marico-models-llm` |
| **Expected additions** | `marico_core/nlu_nlg/{nlu,nlg,fact_checker,lang_id}.py` · `marico_core/nlu_nlg/prompts/*.txt` · `data/templates/nlg_templates.yaml` · `VERSION.txt = core-v4` |
| **Other outputs** | `reports/llm_nlu_eval.csv` · `reports/nlu_eval_report.md` (labelled **synthetic**) · `reports/quota_log.csv` |
| **Publish** | `marico-core` **v4** |
| **Download → `downloads/S8/`** | `llm_nlu_eval.csv`, `nlu_eval_report.md`, `quota_log.csv` |
| **Pass check** | fact-checker blocks 100% of seeded hallucinations; JSON validity and item/quantity accuracy reported with their set label |
| **Your review** | Read ≥ 30 Hindi/English utterances and mark them OK/not OK in `reports/hand_review_hi_en.csv` (kept in the output) |

### S9 — NB05 Speech stack (**GPU**, ≈ 3 h base / 4.5 h planning)
| | |
|---|---|
| **Notebook** | `marico-05-speech-stack` |
| **Settings** | **GPU T4 ×2**, Internet On |
| **Inputs** | `marico-core` (**`core-v4`**), `marico-models-speech`, `marico-test-audio` (v1) |
| **Expected additions to core** | `marico_core/speech/{vad,asr,tts,phrase_cache,telephony_sim}.py` · `data/templates/phrase_bank.yaml` · `VERSION.txt = core-v5` |
| **Expected files for other datasets** | `release/marico-models-speech-v2/phrase_cache/<lang>/*.wav` + `phrase_manifest.json` · `release/marico-test-audio-v2/tts_clips/*.wav` + `noise/*.wav` |
| **Other outputs** | `reports/asr_cer.csv` · `reports/tts_latency.csv` · `reports/speech_report.md` (CER per language, **synthetic vs real**; tier confirmation) |
| **Publish** | (1) `marico-core` **v5**; (2) `marico-models-speech` **v2** — add the `phrase_cache/` + `phrase_manifest.json` files; (3) `marico-test-audio` **v2** — add `tts_clips/` and `noise/` |
| **How to publish (2) and (3)** | Method B (§2.3): download the output, open `release/marico-models-speech-v2/` and `release/marico-test-audio-v2/`, and upload their **contents** via each dataset's **New Version** (existing files are kept). Method A also works with a separate `dataset-metadata.json` per folder. |
| **Download → `downloads/S9/`** | the three reports + `quota_log.csv` + a few sample TTS clips per tier for listening |
| **Pass check** | each language has a measured CER and a decided tier; unsupported languages have a defined fallback |
| **Your review** | Listen to Hindi and English TTS clips; note issues in `downloads/S9/listening_notes.md` |

### S10 — NB06 Voice agent + live demo (**GPU**, ≈ 4 h base / 6 h planning, + live session)
| | |
|---|---|
| **Notebook** | `marico-06-voice-agent-demo` |
| **Settings** | **GPU T4 ×2**, Internet **On** |
| **Inputs** | `marico-core` (**`core-v5`**), `marico-models-llm`, `marico-models-speech` (v2), `marico-test-audio` (v2) |
| **Expected additions to core** | `marico_core/orchestration/{turn_loop,session,logging,app_gradio}.py` · `VERSION.txt = core-v6` |
| **Batch (committed) run outputs** | `artifacts/calls/<call_id>/{transcript.jsonl,call_audio.wav,order.json,tool_trace.json,summary.md}` for the golden path in **Hindi (R022)**, **Hindi→English switch**, and **one Tier-2 language (e.g., Tamil)**; `reports/turn_latency.csv`; `reports/voice_agent_report.md` |
| **Publish** | `marico-core` **v6** |
| **Download → `downloads/S10/`** | `artifacts/calls/` (all), `turn_latency.csv`, `voice_agent_report.md` |
| **Pass check** | golden path order correct; artefacts written; **measured** p50/p95 turn latency recorded |

**Live demo mode (interactive, not committed):** open the notebook with the GPU session, run the *Gradio app* cell (`share=True`), open the printed `https://…gradio.live` URL, use **Start call**. Keep the session alive only while rehearsing/demonstrating (it bills GPU time). Fallbacks: **Plan B** — file-driven mode with `tests/audio/real_clips`; **Plan C** — replay the saved `artifacts/calls/…`.

### S11 — NB07 Evaluation and red-team (**GPU**, ≈ 3 h base / 4.5 h planning)
| | |
|---|---|
| **Notebook** | `marico-07-evaluation-redteam` |
| **Settings** | **GPU T4 ×2**, Internet On |
| **Inputs** | `marico-core` (**`core-v6`**), `marico-models-llm`, `marico-models-speech` (v2), `marico-test-audio` (v2), **`marico-heldout`** |
| **Expected additions to core** | `marico_core/eval/{simulator,scenarios,checkers,leak_detector,scorecard}.py` · `VERSION.txt = core-v7` |
| **Outputs** | `reports/scorecards/dev_matrix.csv` · `heldout.csv` · `redteam.csv` · `realclips.csv` · `scorecard.md` · `failures.md` (failure gallery + fix log) · `heldout_runs.log` (date, core version, `heldout.sha256` match) · `artifacts/orders/orders.jsonl` (orders produced by test runs) · `artifacts/follow_ups/*.jsonl` |
| **Run discipline** | Iterate on the **dev set** (fix → rerun). Set `RUN_HELDOUT=True` **only** for a release-candidate commit; the notebook first verifies the file's SHA-256 against `heldout.sha256` and refuses to run on a mismatch. |
| **Publish** | `marico-core` **v7** |
| **Download → `downloads/S11/`** | `reports/scorecards/` (all), `heldout_runs.log`, `quota_log.csv` |
| **Pass check** | **Invariants = 0** on dev, held-out and red-team (stock violations, unconfirmed orders, privacy leaks, invented discounts, guessed SKU/unit); every metric labelled dev / held-out / real |

### S12 — NB08 Deliverables, order writer, impact and scale (CPU)
| | |
|---|---|
| **Notebook** | `marico-08-deliverables` |
| **Settings** | Accelerator None, Internet On (pip only) |
| **Inputs** | `marico-core` (**`core-v7`**); **notebook outputs** of `marico-06-voice-agent-demo` and `marico-07-evaluation-redteam` (their latest committed versions); `benchmarks` come from their `reports/` folders |
| **Expected additions to core** | `marico_core/oms/{order_writer,validator}.py` · `VERSION.txt = core-v8` |
| **Outputs** | see the tree below |
| **Publish** | `marico-core` **v8** (final) |
| **Download → `downloads/S12/`** | everything in `deliverables/`, `artifacts/orders/`, `artifacts/follow_ups/`, `README.md`, `marico_submission_pack.zip` |
| **Pass check** | all orders validate against `order.schema.json`; every latency figure quoted is a measured one from `turn_latency.csv`; deliverable B is 2–4 pages |

```
deliverables/
├── A_prototype_walkthrough.md
├── B_architecture_note.md          # concise, 2–4 pages
├── B_scale_roadmap.md              # both readings of "5 lakh/day"
├── C_business_logic.md
├── D_business_impact.md
├── E_future_roadmap.md
├── demo_runbook.md  assumptions.md  known_limitations.md  model_cards_and_licences.md
└── diagrams/ architecture.png  call_flow.png  scale_prototype_vs_prod.png
artifacts/orders/ orders.jsonl  orders.csv
artifacts/follow_ups/ callbacks.jsonl  complaints.jsonl  escalations.jsonl  dnc_events.jsonl  market_insights.jsonl
README.md
marico_submission_pack.zip          # deliverables + artifacts + reports + notebook exports
```

### S13 — Demo day
1. **T-60 min:** check the GPU quota indicator (need ≈ 3–4 h available).
2. **T-30 min:** open `marico-06-voice-agent-demo` → Settings: **GPU T4 ×2**, Internet **On** → Inputs: `marico-core` (**latest = `core-v8`**), `marico-models-llm`, `marico-models-speech` (v2), `marico-test-audio` (v2). Set `DEMO_MODE=True` at the top (skips the version assertion and the release/publish cells).
3. **T-20 min:** start the session; run models-load → phrase-cache-warm → Gradio cells; open the `gradio.live` URL; test mic permission.
4. **T-10 min:** run the golden path (R022, Hindi) and one **Surprise me** draw; confirm the raw-ASR and tool-trace panels are visible.
5. Keep ready in another tab: Plan B (file-driven mode) and Plan C (`artifacts/calls/` replay); a screen recording from S10.
6. **After the demo:** stop the session (Session → Stop) so quota is not consumed; log the usage.

### S14 — Final backup and handover
**Download locally (`marico-kaggle/final/`):**
```
notebooks/            # File → Download Notebook for each of the 10 notebooks (current versions)
deliverables/         # from S12
artifacts/            # orders, follow_ups, calls/ (golden-path artefacts), scorecards
reports/              # all reports from S2–S12 (smoke_matrix, nlu/speech/voice/eval reports, quota logs)
release/marico-core/  # core-v8 snapshot
tests/heldout/        # your held-out + red-team files and heldout.sha256
```
Zip as `marico_final_pack.zip`. Keep all Kaggle datasets and notebooks **Private** unless you decide to share them.

---

## 5. Quota ledger (fill after every GPU run)

| Step | Notebook | Base est. (h) | Planning (×1.5) | Actual (h) | Cumulative |
|---|---|---|---|---|---|
| S2 | 00a prefetch (CPU) | 0 | 0 | | |
| S3 | 00 smoke test | 0.75 | 1.1 | | |
| S8 | 04 NLU/NLG | 3.0 | 4.5 | | |
| S9 | 05 speech | 3.0 | 4.5 | | |
| S10 | 06 agent + demo dev | 4.0 | 6.0 | | |
| S11 | 07 evaluation | 3.0 | 4.5 | | |
| S13 | Live demo | 2.5 | 3.75 | | |
| | **Total** | **16.25** | **≈ 24.4** | | |

Recommended split: **Week 1** S0–S9 (≈ 10 h GPU, planning) · **Week 2** S10–S14 (≈ 14 h GPU). Stop at 80% of the weekly quota and re-plan.

---

## 6. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `/kaggle/input/marico-core` missing | Dataset not added as input | **Add Input** → *Your datasets* → `marico-core`; confirm slug with `os.listdir("/kaggle/input")` |
| Bootstrap `assert … core-vN` fails | Wrong dataset version attached | Remove the input and re-add; check the version shown in the Data panel; or open `VERSION.txt` |
| Commit fails but interactive run worked | A cell depends on interactive state, or Accelerator/Internet differs from the saved setting | Restart-and-run-all interactively first; check Settings before **Save & Run All** |
| Output files missing after the session | Not committed | Only committed versions keep `/kaggle/working`; commit, then download |
| `Output exceeds 20 GB` / commit fails | Weights + extras in one output | Split into two datasets (S2 `GROUP`), drop unused models, delete caches before the last cell |
| New dataset has no sub-folders | `kaggle datasets` run without `-r zip` | Re-run with `-r zip`, or use Method B |
| CUDA OOM | Both LLM and speech models on one GPU, or large KV cache | Pin the LLM to GPU 1 in a subprocess (`CUDA_VISIBLE_DEVICES=1`); lower `max_model_len`; use the `SINGLE_GPU` profile with the 3B fallback LLM |
| fp16 NaN / garbage text | Model unsuited to T4 (no bf16) | Use the AWQ/4-bit default; do not use bf16-only models |
| vLLM install slow/fails | Heavy dependency set on every session | Use `marico-wheels`, or the transformers + `outlines` fallback from `model_registry.yaml` |
| Gradio share link not generated / mic blocked | Internet off, tunnel blocked, browser permission | Turn Internet **On**, allow mic in the browser; otherwise Plan B/C |
| Session idle-killed | Idle timeout | Don't leave GPU sessions open; use commits for long runs |
| HF download 401/403 | Gated model | Accept the licence on the HF page; attach `HF_TOKEN` secret |
| Models missing in manifest | Repo renamed/removed | Replace with a current equivalent, update `prefetch_manifest.json` and `model_registry.yaml` |

---

## 7. Final state checklist

- [ ] Datasets exist (all Private): `marico-raw` v1 · `marico-models-llm` v1 · `marico-models-speech` v2 · `marico-core` **v8** · `marico-test-audio` v2 · `marico-heldout` v1 *(optional: `marico-wheels` v1)*
- [ ] Notebooks exist (all Private, each with ≥ 1 successful committed version): `marico-00a-prefetch-models`, `marico-00-day0-smoke-test`, `marico-01-data-contracts-tools`, `marico-02-business-logic`, `marico-03-dialogue-manager`, `marico-04-nlu-nlg-llm`, `marico-05-speech-stack`, `marico-06-voice-agent-demo`, `marico-07-evaluation-redteam`, `marico-08-deliverables`
- [ ] `VERSION.txt` in `marico-core` reads `core-v8`
- [ ] Local backups exist for every step in `downloads/S2 … S12` and in `final/`
- [ ] Quota ledger filled; total GPU hours recorded
- [ ] Held-out run log shows a matching `heldout.sha256`
