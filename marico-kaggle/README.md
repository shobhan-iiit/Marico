# Marico AI telecalling agent: Kaggle build (implementation_plan.md v2 + kaggle_run_guide.md)

## What's in this pack
| Folder | Contents |
|---|---|
| `notebooks/` | The 10 notebooks, named as in the guide §1.1. Import each one with **File → Import Notebook**, then set the title (e.g. `marico-01-data-contracts-tools`), Private. |
| `upload/marico-raw/` | Upload your `Marico_Synthetic_Data.xlsx` and the renamed `Marico_Candidate_Challenge.docx` here (S1). |
| `upload/marico-heldout/` | Held-out **template with 5 worked examples**, plus starter red-team sets (`injection_prompts`, `other_retailer_queries`, `abuse`). Replace or extend the held-out file to at least 30 scripts written by you or a teammate, then re-create `heldout.sha256` (S7). |
| `upload/marico-test-audio/` | `real_clips_transcripts.csv` template. Record at least 10 clips into `real_clips/` (S7). |
| `source/` | The `marico_core` package, configs, lexicons, templates, contracts and tests that the notebooks write with `%%writefile`. Also includes the generator (`build_notebooks.py`) if you edit code and want to regenerate the notebooks. |
| `dryrun_reports/` | Reports from a **CPU dry run** of NB01–NB08 in a simulated `/kaggle` layout. GPU numbers in them are placeholders. |

## Run order (guide §4)
S0 account → S1 `marico-raw` → S2 NB00a (twice: `GROUP="llm"`, then `"speech"`) → S3 NB00 → S4 NB01 → S5 NB02 → S6 NB03 → S7 upload
held-out set and clips → S8 NB04 → S9 NB05 → S10 NB06 → S11 NB07 → S12 NB08 → S13 demo (NB06, `DEMO_MODE=True`, attach `core-v8`).

- Every notebook prints its version check (`core-vN` → `core-vN+1`). Its last cells release `/kaggle/working/release/marico-core/` and print the Method B publish steps. Set `PUBLISH_WITH_API=True` for Method A.
- **NB01 can run before NB00.** It then writes a placeholder `model_registry.yaml`; re-run NB01 with NB00's output attached once NB00 has run.
- NB06–NB08 read models and earlier outputs by searching `/kaggle/input`, so the mount path doesn't matter.

## Run locally (CPU)

The notebooks target Kaggle, but `source/dryrun.py` can execute the CPU-compatible workflow on your computer. It redirects `/kaggle/input` and `/kaggle/working` into a local `local_run/` folder and simulates publishing each `marico-core` version. GPU model-loading and the public Gradio demo require Kaggle/GPU and are not part of this local CPU run.

1. Install Python 3.10+ and Jupyter's execution dependencies in a virtual environment:
   ```bash
   python -m venv .venv
   # macOS/Linux
   source .venv/bin/activate
   # Windows PowerShell: .venv\\Scripts\\Activate.ps1
   python -m pip install --upgrade pip nbformat nbclient ipykernel numpy pandas openpyxl \\
     pyyaml jsonschema pydantic pyarrow pytest requests matplotlib streamlit
   ```
2. Put `Marico_Synthetic_Data.xlsx` and, optionally, `Marico_Candidate_Challenge.docx` in `marico-kaggle/upload/marico-raw/`. Those source files are not bundled here; request them from the project owner if you do not have them.
3. From the repository root, run the CPU notebooks in order:
   ```bash
   python marico-kaggle/source/dryrun.py --fresh --raw-dir marico-kaggle/upload/marico-raw \\
     01_data_audit_contracts_and_tools \\
     02_business_logic_engine \\
     03_dialogue_manager
   ```
   If your workbook is elsewhere, point `--raw-dir` to its folder. NB01–NB08 can be run in one command; the CPU runner carries each simulated dataset version forward. NB00a model prefetch and NB00 GPU smoke testing are skipped locally because they download/load GPU model weights.
4. The later GPU notebooks use dry-run fallbacks locally. They exercise application logic but do not verify real model inference or GPU performance:
   ```bash
   python marico-kaggle/source/dryrun.py --heldout \\
     04_nlu_nlg_llm_layer 05_speech_stack 06_voice_agent_and_live_demo \\
     07_evaluation_and_redteam 08_deliverables_oms_impact_scale
   ```

Outputs and executed notebook copies are written to `marico-kaggle/source/dryrun_out/`; the local simulated Kaggle input and working directories are under `marico-kaggle/local_run/`. To restart with fresh raw inputs, pass `--fresh --raw-dir <folder>` again.

### Open the local interactive UI

After NB08 has completed, start the Streamlit interface from the repository root:

```bash
.venv/bin/streamlit run marico-kaggle/streamlit_app.py
```

Open the local URL printed in the terminal. Select a retailer, start a simulated call, and type the retailer's messages in the chat box. The UI displays the agent replies, evolving order draft, retailer details and recent tool activity. It uses rule-based NLU and template replies; it does not require downloaded language or speech models. To point it at a different built release, set `MARICO_CORE_DIR` to that `release/marico-core` directory before starting Streamlit.

## Verified here vs. on Kaggle only
**Verified (CPU, Python 3.13 and 3.10):**
- 132 unit tests pass.
- All 19 provided scenarios, 13 added scenarios and 5 surprise combinations pass with the rule-based language parser.
- 200 random fuzz calls found 0 rule violations.
- The 5 held-out examples and 20 red-team attacks pass.
- NB01–NB08 execute end to end in a simulated `/kaggle` layout with dataset publishing simulated.
- The Gradio app builds, launches, and completes an order through its handlers.

**Only runnable on a Kaggle GPU:** the model-loading paths (vLLM/Qwen AWQ, IndicConformer, faster-whisper, Indic Parler-TTS, MMS-TTS) in NB00 and NB04–NB07. They are written against the models' documented APIs and every component has a fallback:
- no LLM → rule parser + templates;
- no speech → text mode;
- vLLM failure → transformers.

**NB00 exists to surface load problems first.** If something fails there, the fix belongs in `model_registry.yaml` or the version pins (`VLLM_SPEC` in the notebooks).

## Data issues found (asserted in NB01, recorded in `data_audit_report.md`)
- **R022 (golden-path retailer) has only 11 units of Parachute 500 ml** at D003. An order of 15 triggers the stock-shortfall flow, so the golden path orders 10.
- Saffola Active 1 litre is also sold as a 1-litre pack. The plan lists only Gold as packs.
- The inventory sheet has 200 rows (README says 100). The scenarios sheet has 19 (the document says 20).
- The plan's cross-sell figures reproduce exactly: 28 / 71 / 47 / 100 on all retailers, and personal care 90 on callable retailers only.
- "Parachute 200 ml" matches 3 SKUs: plain, Jasmine and Aloe Vera. Following "never guess", the agent asks which one, unless it has just named the SKU itself.

## Deviations from the guide's file lists
- **NB03 writes some files the guide assigns to NB04:**
  - `nlg_templates.yaml`, `lang_id.py` and `intent_keywords.yaml` (the CPU agent needs them);
  - NB04 adds the LLM NLU/NLG on top.
- **Extra modules:**
  - `contracts.py`, `textutil.py`, `store.py`, `factory.py` (NB01);
  - `dialogue/testkit.py`, `dialogue/invariants.py` (NB03);
  - `nlu_nlg/llm_client.py`, `nlu_eval.py`, `orchestration/runtime.py` (NB04/NB06);
  - `speech/audio_io.py`, `metrics.py`, `textnorm.py` (NB05);
  - `analytics/` (NB08).
- **Reports travel with the package.** Each notebook copies its reports into `marico-core/docs/reports/` so NB08 can package them.
- **vLLM is installed in an isolated venv** (`/tmp/vllm-venv`, not saved to output), so the kernel's torch and transformers stay untouched.
  - For `marico-wheels`, put the downloaded wheels in a folder named `wheels/`.
- **NB06 has a `DEMO_MODE` switch** in its first cell.
  - Committed runs produce the golden-path artefacts.
  - Demo mode launches the app and skips the release cells.
