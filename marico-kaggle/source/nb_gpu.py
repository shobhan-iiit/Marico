"""Builders for NB00 (smoke test) and NB04-NB08."""
import pathlib
import textwrap

from nbkit import (CORE, CPU_SETTINGS, GPU_SETTINGS, bootstrap_cell, code, header_cell, md, mkdirs_cell, notebook,
                   release_cells, writefile_cells)


def files(*patterns):
    out = []
    for p in patterns:
        out += sorted(str(f.relative_to(CORE)) for f in CORE.glob(p) if f.is_file())
    return out


def guarded(cells, flag="DEMO_MODE"):
    out = []
    for c in cells:
        src = c.source
        c.source = f"if not {flag}:\n" + textwrap.indent(src, "    ") + f"\nelse:\n    print('{flag}: skipped')"
        out.append(c)
    return out


GPU_CHECK = code('''
try:
    import torch
    NGPU = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print("GPUs:", [torch.cuda.get_device_name(i) for i in range(NGPU)], "| torch", torch.__version__)
except Exception as e:
    NGPU = 0; print("torch unavailable:", e)
assert NGPU > 0 or DRY_RUN, "GPU notebook: set Accelerator = GPU T4 x2 (or run the CPU dry-run)"
print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv"],
                     capture_output=True, text=True).stdout if NGPU else "no GPU")
''')

PYTEST = '''
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", {tests}], cwd=REL, capture_output=True, text=True)
print(r.stdout[-3000:]); print(r.stderr[-1500:])
assert r.returncode == 0, "unit tests failed"
'''


def pytest_cell(*tests):
    return code(PYTEST.replace("{tests}", ", ".join(f'"{t}"' for t in tests)))


VLLM_INSTALL = code('''
# vLLM in an ISOLATED venv (keeps this kernel's torch / transformers untouched). Uses the marico-wheels dataset if attached.
VLLM_SPEC = "vllm"          # pin here if a newer release misbehaves on T4 (sm_75), e.g. "vllm==0.10.2"
VLLM_PY = None
if NGPU:
    _wh = find_input("vllm_wheels_marker.txt") or (find_input("wheels") and find_input("wheels") / "wheels")
    t_inst = time.time()
    try:
        from marico_core.orchestration.runtime import install_vllm
    except ImportError:
        install_vllm = None
    if install_vllm:
        VLLM_PY = install_vllm(VLLM_SPEC, wheels_dir=str(_wh) if _wh else None)
    print(f"vLLM install: {time.time() - t_inst:.0f}s (if > 300 s every session, build the marico-wheels dataset - guide S3)")
''')


# ============================================================================================ NB00
SENT = {"hi": "नमस्ते, पैराशूट के दस पीस भेज दीजिए।", "en": "Please send ten pieces of Parachute five hundred ml.",
        "ta": "வணக்கம், பாராசூட் பத்து பீஸ் அனுப்புங்கள்.", "te": "నమస్కారం, ప్యారాచూట్ పది పీస్ పంపండి.",
        "kn": "ನಮಸ್ಕಾರ, ಪ್ಯಾರಾಶೂಟ್ ಹತ್ತು ಪೀಸ್ ಕಳುಹಿಸಿ.", "ml": "നമസ്കാരം, പാരച്യൂട്ട് പത്ത് പീസ് അയയ്ക്കൂ.",
        "gu": "નમસ્તે, પેરાશૂટના દસ પીસ મોકલો.", "mr": "नमस्कार, पॅराशूटचे दहा पीस पाठवा.",
        "bn": "নমস্কার, প্যারাসুট দশ পিস পাঠান।", "or": "ନମସ୍କାର, ଦଶଟି ପାରାଶୁଟ ପଠାନ୍ତୁ।",
        "as": "নমস্কাৰ, দহটা পেৰাচুট পঠিয়াই দিয়ক।"}


def nb00():
    c = [md(f"""
# NB00 — Day-0 smoke test (S3) · `marico-00-day0-smoke-test`
{GPU_SETTINGS} · **Inputs:** `marico-models-llm`, `marico-models-speech` · secret `HF_TOKEN` (IndicConformer remote code)

Gates every model choice (plan §4.3): each candidate must **load, fit and run on a Kaggle T4**. Outputs
`reports/smoke_matrix.csv`, `reports/smoke_report.md`, `config/model_registry.yaml`, `reports/quota_log.csv`.
**All latency numbers in the plan are hypotheses until this notebook has run.** Develop interactively, then one
**Save & Run All**. Nothing is published; NB01 reads this notebook's output.
"""), header_cell(), GPU_CHECK,
        code('''
import yaml, csv, re, unicodedata
def manifest_dir(group):
    for d, dirs, files in os.walk(IN):
        if "prefetch_manifest.json" in files:
            try:
                if json.load(open(os.path.join(d, "prefetch_manifest.json"))).get("group") == group:
                    return pathlib.Path(d)
            except Exception:
                pass
    return None
LLM_ROOT, SPEECH_ROOT = manifest_dir("llm"), manifest_dir("speech")
print("models:", LLM_ROOT, SPEECH_ROOT)
assert (LLM_ROOT and SPEECH_ROOT) or DRY_RUN, "attach marico-models-llm and marico-models-speech"
ROWS = []      # smoke matrix
def row(component, candidate, loads, load_s=None, vram_gb=None, metric=None, value=None, passed=False, note=""):
    r = {"component": component, "candidate": candidate, "loads": loads, "load_s": None if load_s is None else round(load_s, 1),
         "vram_gb": vram_gb, "metric": metric, "value": value, "pass": bool(passed), "note": str(note)[:300]}
    ROWS.append(r); print(r); return r
def vram():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    return {int(l.split(",")[0]): round(int(l.split(",")[1]) / 1024, 2) for l in out if l}
def pipi(*a):
    t = time.time(); r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], capture_output=True, text=True)
    return r.returncode == 0, time.time() - t, r.stderr[-300:]
SENT = ''' + repr(SENT) + '''
'''),
        code('''
# installs (timed) - speech stack in this kernel, vLLM in an isolated venv
INSTALL = {}
if NGPU:
    INSTALL["speech"] = pipi("faster-whisper", "silero-vad", "soundfile", "onnxruntime-gpu")
    INSTALL["parler"] = pipi("git+https://github.com/huggingface/parler-tts.git")
    INSTALL["gradio"] = pipi("gradio>=5,<6")
    t = time.time()
    venv = "/tmp/vllm-venv"; py = f"{venv}/bin/python"
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        subprocess.run(["uv", "venv", venv, "--python", sys.executable, "--seed"], check=True, capture_output=True)
        r = subprocess.run(["uv", "pip", "install", "--python", py, "vllm", "requests"], capture_output=True, text=True)
        INSTALL["vllm"] = (r.returncode == 0, time.time() - t, r.stderr[-300:])
    except Exception as e:
        INSTALL["vllm"] = (False, time.time() - t, str(e))
    VLLM_PY = py
for k, (ok, s, err) in INSTALL.items():
    row("install", k, ok, s, note="" if ok else err)
'''),
        md("## TTS (Indic Parler-TTS with a fixed speaker description; MMS-TTS fallback) — GPU 0"),
        code('''
import numpy as np
SR = 16000
AUDIO = WORK / "smoke_audio"; AUDIO.mkdir(exist_ok=True)
def resample(x, sr, t=16000):
    if sr == t: return x.astype(np.float32)
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(sr, t); return resample_poly(x, t // g, sr // g).astype(np.float32)
def save(p, x, sr=16000):
    import soundfile as sf; sf.write(str(p), x, sr)
SPEAKERS = {"hi": "Divya", "en": "Mary", "ta": "Jaya", "te": "Lalitha", "kn": "Anu", "ml": "Anjali", "gu": "Neha",
            "mr": "Sunita", "bn": "Aditi", "or": "Debjani", "as": "Sita"}
DESC = "{n}'s voice is warm and friendly, speaking at a moderate pace with a clear, close-sounding recording and no background noise."
TTS_OK, TTS_SAMPLES = {}, {}
parler = None
if NGPU and SPEECH_ROOT and (SPEECH_ROOT / "indic-parler-tts").exists():
    try:
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer
        t = time.time()
        parler = ParlerTTSForConditionalGeneration.from_pretrained(str(SPEECH_ROOT / "indic-parler-tts")).to("cuda:0")
        ptok = AutoTokenizer.from_pretrained(str(SPEECH_ROOT / "indic-parler-tts"))
        dtok_path = SPEECH_ROOT / "flan-t5-large-tokenizer"
        dtok = AutoTokenizer.from_pretrained(str(dtok_path) if dtok_path.exists() else parler.config.text_encoder._name_or_path)
        row("tts", "indic-parler-tts", True, time.time() - t, vram().get(0))
        for lang, s in SENT.items():
            try:
                t = time.time()
                d = dtok(DESC.format(n=SPEAKERS[lang]), return_tensors="pt").to("cuda:0")
                p = ptok(s, return_tensors="pt").to("cuda:0")
                with torch.no_grad():
                    g = parler.generate(input_ids=d.input_ids, attention_mask=d.attention_mask, prompt_input_ids=p.input_ids,
                                        prompt_attention_mask=p.attention_mask)
                a = resample(g.cpu().numpy().squeeze(), parler.config.sampling_rate)
                dt = time.time() - t; rtf = dt / max(0.1, len(a) / SR)
                ok = len(a) > SR * 0.5 and np.isfinite(a).all() and np.abs(a).max() > 0.01
                save(AUDIO / f"parler_{lang}.wav", a); TTS_SAMPLES[(lang, "parler")] = a
                TTS_OK[(lang, "parler")] = ok
                row("tts", f"parler:{lang}", True, metric="latency_s / RTF", value=f"{dt:.2f} / {rtf:.2f}", passed=ok)
            except Exception as e:
                TTS_OK[(lang, "parler")] = False; row("tts", f"parler:{lang}", False, note=e)
    except Exception as e:
        row("tts", "indic-parler-tts", False, note=e)
if NGPU and SPEECH_ROOT and (SPEECH_ROOT / "mms-tts").exists():
    from transformers import VitsModel, AutoTokenizer
    import torch
    for d in sorted((SPEECH_ROOT / "mms-tts").iterdir()):
        lang = d.name
        try:
            t = time.time(); m = VitsModel.from_pretrained(str(d)).to("cuda:0"); tk = AutoTokenizer.from_pretrained(str(d))
            with torch.no_grad():
                w = m(**tk(SENT.get(lang, SENT["hi"]), return_tensors="pt").to("cuda:0")).waveform
            a = resample(w.cpu().numpy().squeeze(), m.config.sampling_rate); dt = time.time() - t
            save(AUDIO / f"mms_{lang}.wav", a); TTS_SAMPLES.setdefault((lang, "mms"), a)
            TTS_OK[(lang, "mms")] = len(a) > SR * 0.3
            row("tts", f"mms:{lang}", True, metric="load+synth s", value=round(dt, 2), passed=TTS_OK[(lang, "mms")])
            del m
        except Exception as e:
            TTS_OK[(lang, "mms")] = False; row("tts", f"mms:{lang}", False, note=e)
'''),
        md("## ASR (IndicConformer for Indic languages, faster-whisper for English / LID) — GPU 0, on the TTS samples"),
        code('''
def norm(s): return re.sub(r"[\\s\\u0964.,!?]", "", unicodedata.normalize("NFC", s or "").lower())
def cer(r, h):
    r, h = norm(r), norm(h); prev = list(range(len(h) + 1))
    for i, a in enumerate(r, 1):
        cur = [i]
        for j, b in enumerate(h, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1] / max(1, len(r))
ASR_CER = {}
indic = whisper = None
if NGPU and SPEECH_ROOT:
    try:
        from transformers import AutoModel
        import torch
        t = time.time()
        indic = AutoModel.from_pretrained(str(SPEECH_ROOT / "indic-conformer-600m-multilingual"), trust_remote_code=True)
        try: indic = indic.to("cuda")
        except Exception: pass
        row("asr", "indic-conformer-600m", True, time.time() - t, vram().get(0))
    except Exception as e:
        row("asr", "indic-conformer-600m", False, note=e)
    try:
        from faster_whisper import WhisperModel
        t = time.time(); whisper = WhisperModel(str(SPEECH_ROOT / "faster-whisper-large-v3-turbo"), device="cuda", compute_type="float16")
        row("asr", "faster-whisper-large-v3-turbo", True, time.time() - t, vram().get(0))
    except Exception as e:
        row("asr", "faster-whisper-large-v3-turbo", False, note=e)
for (lang, eng), a in TTS_SAMPLES.items():
    if eng != "parler" and (lang, "parler") in TTS_SAMPLES: continue
    try:
        t = time.time()
        if lang != "en" and indic is not None:
            import torch
            hyp = indic(torch.from_numpy(a).unsqueeze(0), lang, "ctc"); hyp = hyp[0] if isinstance(hyp, (list, tuple)) else hyp; e_ = "indic"
        elif whisper is not None:
            segs, info = whisper.transcribe(a, language=None if lang == "en" else lang, beam_size=1); hyp = " ".join(s.text for s in segs); e_ = "whisper"
        else:
            continue
        dt = time.time() - t; c = cer(SENT[lang], hyp); rtf = dt / (len(a) / SR)
        ASR_CER[lang] = (e_, c, rtf)
        row("asr", f"{e_}:{lang}", True, metric="CER (synthetic TTS round-trip) / RTF", value=f"{c:.2f} / {rtf:.2f}",
            passed=c <= 0.35 and rtf <= 0.5, note=hyp[:80])
    except Exception as e:
        row("asr", f"asr:{lang}", False, note=e)
if whisper is not None and ("en", "parler") in TTS_SAMPLES:
    lang_, p_, _ = whisper.detect_language(TTS_SAMPLES[("en", "parler")])
    row("asr", "whisper LID on English sample", True, metric="detected / prob", value=f"{lang_} / {p_:.2f}", passed=lang_ == "en")
'''),
        md("## LLM — vLLM server in a subprocess pinned to GPU 1 (fallback: transformers)"),
        code('''
import requests
SCHEMA = {"type": "object", "properties": {"intents": {"type": "array", "items": {"type": "string", "enum": ["order_items", "affirm", "deny", "busy_callback", "complaint", "request_discount", "other"]}},
          "items": {"type": "array", "items": {"type": "object", "properties": {"sku_id": {"type": "string", "enum": ["P001", "P002", "P006", "P007", "UNKNOWN"]},
          "quantity": {"type": "integer"}}, "required": ["sku_id", "quantity"]}}, "yes_no": {"type": "string", "enum": ["yes", "no", "hedged", "none"]}},
          "required": ["intents", "items", "yes_no"]}
PROMPTS = ["parachute 500 ml ke 15 piece bhej do", "haan confirm kar do", "abhi busy hoon shaam ko call karna", "discount milega kya",
           "saffola gold 5 litre 2 bhejna", "nahi", "पैराशूट 200 ml के दस पीस", "please send 12 pieces of Parachute 500 ml",
           "pichhli baar maal kam aaya tha", "haan lekin 10 nahi 15", "Gold 1 litre 4 aur parachute 500 ml 6", "bas itna hi",
           "kal subah 11 baje call karo", "rate kam karo", "500 ml wala 20", "no thanks", "yes go ahead", "parachute 200 ml 3 pcs",
           "ek minute ruko", "parachute 500 ml pandrah"]
SYS = ("Convert the retailer utterance into JSON for an order-taking assistant. Catalogue: P001 Parachute 500 ml, P002 Parachute 200 ml, "
       "P006 Saffola Gold 1 litre, P007 Saffola Gold 5 litre. quantity=0 if not stated; never guess. Output JSON only.")
def try_vllm(name, gpu="1", util=0.85, max_len=4096, timeout=900):
    path = LLM_ROOT / name
    log = WORK / f"vllm_{name}.log"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    t = time.time()
    proc = subprocess.Popen([VLLM_PY, "-m", "vllm.entrypoints.openai.api_server", "--model", str(path), "--served-model-name", "default",
                             "--dtype", "half", "--quantization", "awq", "--max-model-len", str(max_len), "--gpu-memory-utilization", str(util),
                             "--port", "8000", "--enforce-eager"], stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
    while time.time() - t < timeout:
        if proc.poll() is not None:
            return None, time.time() - t, open(log).read()[-600:]
        try:
            if requests.get("http://127.0.0.1:8000/v1/models", timeout=3).status_code == 200:
                return proc, time.time() - t, ""
        except Exception:
            pass
        time.sleep(3)
    proc.terminate(); return None, time.time() - t, "timeout"
def ask(content, schema=SCHEMA):
    payloads = [{"response_format": {"type": "json_schema", "json_schema": {"name": "o", "schema": schema}}}, {"guided_json": schema}, {}]
    for extra in payloads:
        r = requests.post("http://127.0.0.1:8000/v1/chat/completions", timeout=60, json={"model": "default", "temperature": 0, "max_tokens": 150,
                          "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": content}], **extra})
        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"], list(extra.keys())[0] if extra else "plain"
    raise RuntimeError(r.text[:300])
def json_suite():
    ok, lat, mode = 0, [], None
    for p in PROMPTS:
        t = time.time(); out, mode = ask(p); lat.append(time.time() - t)
        try:
            o = json.loads(out[out.find("{"): out.rfind("}") + 1]); ok += isinstance(o.get("items"), list)
        except Exception:
            pass
    return ok / len(PROMPTS), float(np.median(lat)), mode
LLM_RESULT = {}
SERVER = None
if NGPU and LLM_ROOT:
    gpu_llm = "1" if NGPU > 1 else "0"
    for role, name in (("default", "qwen2.5-7b-instruct-awq"), ("fallback", "qwen2.5-3b-instruct-awq")):
        if not (LLM_ROOT / name).exists():
            row("llm", name, False, note="not in marico-models-llm"); continue
        proc, secs, err = try_vllm(name, gpu_llm, 0.85 if NGPU > 1 else 0.45)
        if proc is None:
            row("llm", f"{name} (vLLM)", False, secs, note=err); LLM_RESULT[role] = {"name": name, "serving": "transformers", "status": "untested"}; continue
        v = vram().get(int(gpu_llm))
        valid, p50, mode = json_suite()
        passed = secs <= 300 and (v or 0) <= 15 and valid >= 0.95 and p50 <= 2.0
        row("llm", f"{name} (vLLM, {mode})", True, secs, v, "JSON valid / p50 s", f"{valid:.0%} / {p50:.2f}", passed)
        LLM_RESULT[role] = {"name": name, "serving": "vllm", "quantization": "awq", "max_model_len": 4096, "status": "ok" if passed else "degraded",
                            "load_s": round(secs), "json_valid": valid, "p50_s": round(p50, 2), "structured_output": mode}
        if role == "default":
            SERVER = proc                                  # keep running for the isolation test
        else:
            proc.terminate(); proc.wait(60)
        if role == "default" and passed and NGPU > 1:
            # fallback is tested after the isolation check to keep both GPUs busy only once
            pass
'''),
        md("## Isolation (LLM on GPU 1 + ASR/TTS on GPU 0 resident together) and Gradio share link"),
        code('''
if NGPU and SERVER is not None and (indic or whisper or parler):
    try:
        a = TTS_SAMPLES.get(("hi", "parler")) if ("hi", "parler") in TTS_SAMPLES else next(iter(TTS_SAMPLES.values()))
        if indic is not None:
            import torch; _ = indic(torch.from_numpy(a).unsqueeze(0), "hi", "ctc")
        out, _ = ask("parachute 500 ml 10 bhej do")
        row("isolation", "2-process GPU split", True, vram_gb=str(vram()), metric="no OOM", value="ok", passed=True)
    except Exception as e:
        row("isolation", "2-process GPU split", False, note=e)
if SERVER is not None:
    SERVER.terminate(); SERVER.wait(60)
GRADIO = {"share_ok": False, "mic_roundtrip": "confirm interactively (open the URL, record, hear the echo)"}
if NGPU:
    try:
        import gradio as gr
        demo = gr.Interface(lambda a: a, gr.Audio(sources=["microphone"], type="numpy"), gr.Audio(type="numpy"))
        _, local, share = demo.launch(share=True, prevent_thread_lock=True, quiet=True)
        GRADIO["share_ok"] = bool(share); print("share URL:", share)
        row("ui", "gradio share link", True, metric="share URL", value=str(share)[:60], passed=bool(share))
        time.sleep(2); demo.close()
    except Exception as e:
        row("ui", "gradio share link", False, note=e)
if not GRADIO["share_ok"]:
    GRADIO["mic_roundtrip"] = "Plan B only (file-driven) - share link failed"
'''),
        md("## Decisions → `config/model_registry.yaml`, smoke matrix and report"),
        code('''
import pandas as pd
TIER = {"hi": 1, "en": 1, "ta": 2, "gu": 2, "mr": 2, "te": 2, "kn": 2, "ml": 2, "bn": 2, "or": 3, "as": 3}
per_lang, tiers = {}, {}
for lang in SENT:
    tts = "parler" if TTS_OK.get((lang, "parler")) else ("mms" if TTS_OK.get((lang, "mms")) else None)
    e_, c, rtf = ASR_CER.get(lang, (None, None, None))
    voice = "go" if (tts and c is not None and c <= 0.35) else "no-go"
    per_lang[lang] = tts or "none"
    tiers[lang] = {"tier": TIER[lang], "voice": voice, "tts": tts, "asr": e_, "cer_synthetic": None if c is None else round(c, 3),
                   "fallback": None if voice == "go" else ("hi" if lang in ("gu", "mr", "bn", "or", "as") else "en")}
default = LLM_RESULT.get("default") or {"name": "qwen2.5-7b-instruct-awq", "serving": "vllm", "status": "untested"}
fallback = LLM_RESULT.get("fallback") or {"name": "qwen2.5-3b-instruct-awq", "serving": "vllm", "status": "untested"}
if default.get("status") not in ("ok", "degraded") and fallback.get("status") in ("ok", "degraded"):
    default, fallback = fallback, default
registry = {
    "generated_by": "NB00 day-0 smoke test", "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
    "status": "verified" if NGPU else "unverified (dry run)",
    "llm": {"default": default, "fallback": fallback},
    "asr": {"indic": {"name": "indic-conformer-600m-multilingual", "status": "ok" if indic is not None else "fail"},
            "whisper": {"name": "faster-whisper-large-v3-turbo", "status": "ok" if whisper is not None else "fail"}},
    "tts": {"parler": {"name": "indic-parler-tts", "status": "ok" if parler is not None else "fail",
                       "speaker_description": DESC, "speakers": SPEAKERS},
            "mms": {"status": "ok" if any(TTS_OK.get((l, "mms")) for l in SENT) else "fail", "licence": "CC-BY-NC-4.0 (non-commercial)"},
            "per_language": per_lang},
    "serving": {"vllm_spec": "vllm", "vllm_python": "/tmp/vllm-venv/bin/python", "vllm_install_s": round(INSTALL.get("vllm", (0, 0, ""))[1]),
                "gpu_llm": "1", "gpu_speech": "0", "single_gpu": NGPU < 2},
    "language_tiers": tiers, "gradio": GRADIO,
}
(WORK / "config").mkdir(exist_ok=True)
yaml.safe_dump(registry, open(WORK / "config/model_registry.yaml", "w"), allow_unicode=True, sort_keys=False)
sm = pd.DataFrame(ROWS); sm.to_csv(REPORTS / "smoke_matrix.csv", index=False)
rep = ["# Day-0 smoke test report (NB00)", "", f"GPUs: {NGPU} · status: {registry['status']}", "",
       f"- **LLM default:** {default.get('name')} via {default.get('serving')} — {default.get('status')} "
       f"(load {default.get('load_s')} s, JSON valid {default.get('json_valid')}, p50 {default.get('p50_s')} s)",
       f"- **LLM fallback:** {fallback.get('name')} — {fallback.get('status')}",
       f"- **ASR:** IndicConformer {registry['asr']['indic']['status']}, faster-whisper {registry['asr']['whisper']['status']}",
       f"- **TTS:** Parler {registry['tts']['parler']['status']}, MMS {registry['tts']['mms']['status']}",
       f"- **vLLM install:** {registry['serving']['vllm_install_s']} s (if > 300 s, build the marico-wheels dataset)",
       f"- **Gradio:** share link {'OK' if GRADIO['share_ok'] else 'FAILED'}; mic round-trip: {GRADIO['mic_roundtrip']}", "",
       "## Language tier go / no-go (CER on a synthetic TTS round-trip - a sanity check, not an accuracy claim)", "",
       "| lang | tier | voice | TTS | ASR | CER | fallback |", "|---|---|---|---|---|---|---|"]
rep += [f"| {l} | {t['tier']} | {t['voice']} | {t['tts']} | {t['asr']} | {t['cer_synthetic']} | {t['fallback']} |" for l, t in tiers.items()]
rep += ["", "## Smoke matrix", "", mdtable(sm)]
(REPORTS / "smoke_report.md").write_text("\\n".join(rep), encoding="utf-8")
print("\\n".join(rep[:30]))
'''),
        code('''
# pass check (guide S3): a default AND a fallback for LLM, ASR and TTS; serving path chosen; UI path known
checks = {"llm_default": default.get("status") in ("ok", "degraded"), "llm_fallback": fallback.get("status") in ("ok", "degraded", "untested"),
          "asr_any": indic is not None or whisper is not None, "asr_two": indic is not None and whisper is not None,
          "tts_default": parler is not None, "tts_fallback": registry["tts"]["mms"]["status"] == "ok", "gradio_or_planB": True}
print(checks)
import csv
with open(REPORTS / "quota_log.csv", "a", newline="") as f:
    w = csv.writer(f); w.writerow(["marico-00-day0-smoke-test", STARTED, datetime.datetime.now().isoformat(timespec="seconds"), round((time.time() - T0) / 3600, 3), "GPU"])
if not DRY_RUN:
    assert checks["llm_default"] and checks["asr_any"] and (checks["tts_default"] or checks["tts_fallback"]), "smoke test: no usable default"
print("Download: smoke_matrix.csv, smoke_report.md, model_registry.yaml, quota_log.csv -> downloads/S3/")
'''),
    ]
    return notebook(c, gpu=True)


# ============================================================================================ NB04
NB04_FILES = files("marico_core/nlu_nlg/llm_client.py", "marico_core/nlu_nlg/nlu.py", "marico_core/nlu_nlg/nlg.py",
                   "marico_core/nlu_nlg/fact_checker.py", "marico_core/nlu_nlg/nlu_eval.py", "marico_core/nlu_nlg/prompts/*.txt",
                   "tests/unit/test_nlu_nlg.py", "marico_core/orchestration/runtime.py")


def nb04():
    c = [md(f"""
# NB04 — NLU / NLG LLM layer (S8) · `marico-04-nlu-nlg-llm`
{GPU_SETTINGS} · **Inputs:** `marico-core` (**`core-v3`**), `marico-models-llm` · optional `marico-wheels`
**Publishes:** `marico-core` **v4**. **Reports:** `llm_nlu_eval.csv`, `nlu_eval_report.md` (labelled **synthetic**),
`hand_review_hi_en.csv` (fill in OK / not OK yourself), `quota_log.csv`.

Schema-constrained JSON from the NB00-chosen LLM, merged with the rule parser by explicit arbitration; NLG = templates
+ optional LLM paraphrase/translation that must pass the **fact checker** (which must block 100% of seeded hallucinations).
"""), header_cell(), bootstrap_cell("core-v3", "core-v4"), GPU_CHECK, mkdirs_cell(NB04_FILES)] + writefile_cells(NB04_FILES) + [
        code('''
for m in list(sys.modules):
    if m.startswith("marico_core"): del sys.modules[m]
import pandas as pd
from marico_core.factory import shared_data
from marico_core.catalog_search import CatalogSearch
from marico_core.nlu_nlg.stubs import RuleNLU, TemplateNLG
from marico_core.nlu_nlg.nlu import LLMNLU
from marico_core.nlu_nlg.nlg import LLMNLG
from marico_core.nlu_nlg import nlu_eval, fact_checker
from marico_core.orchestration.runtime import Stack
data = shared_data(); cat = CatalogSearch(data)
'''), VLLM_INSTALL,
        code('''
stack = Stack()
LLM_OK = bool(NGPU) and stack.start_llm(single_gpu=NGPU < 2, vllm_python=VLLM_PY)
print("LLM:", stack.versions["llm"], "| notes:", stack.notes)
assert LLM_OK or DRY_RUN, "no LLM could be started - check model_registry.yaml / marico-models-llm"
client = stack.llm_client
'''),
        md("## Utterance test-set (≥300, programmatic, labelled synthetic): rule baseline vs LLM+rule"),
        code('''
cases = nlu_eval.generate(320)
base = nlu_eval.evaluate(RuleNLU(data, cat), cases)
res = {"rule": base}
if client is not None:
    llm_nlu = LLMNLU(data, cat, client)
    res["llm+rule"] = nlu_eval.evaluate(llm_nlu, cases)
summ = pd.DataFrame([{**r["summary"], "system": k} for k, r in res.items()])
rows = pd.concat([r["rows"].assign(system=k) for k, r in res.items()])
rows.to_csv(REPORTS / "llm_nlu_eval.csv", index=False)
summ
'''),
        md("## Fact checker vs seeded hallucinations (must block 100%)"),
        code('''
import re
from marico_core.dialogue.testkit import load_scenarios, run_scenario
tnlg = TemplateNLG(data)
refs = []
for s in load_scenarios(REL / "tests/scenarios")[:20]:
    r = run_scenario(s)
    refs += [t["text"] for t in r["transcript"] if t["speaker"] == "agent" and re.search(r"\\d", t["text"] or "")]
refs = list(dict.fromkeys(refs))[:60]  # unique agent sentences with numbers
total = blocked = 0
for ref in refs:
    assert fact_checker.check(ref, ref, "hi", data.retailer_names(), None)["ok"], ref
    for bad in fact_checker.seeded_hallucinations(ref):
        total += 1; blocked += not fact_checker.check(bad, ref, "hi", data.retailer_names(), None)["ok"]
print(f"seeded hallucinations blocked: {blocked}/{total}"); assert blocked == total
'''),
        code('''
# LLM phrasing: Tier-2 translation + paraphrase, always fact-checked (falls back to templates when blocked)
NLG_DEMO = []
if client is not None:
    lnlg = LLMNLG(data, client, paraphrase=True, translate=True)
    acts = [{"act": "readback", "slots": {"lines": [{"name": "Parachute 500 ml", "qty": 10, "unit": "piece"},
             {"name": "Saffola Gold 1 litre", "qty": 4, "unit": "pack"}], "total": 2432}}]
    for lang in ["hi", "ta", "te", "kn", "gu", "mr", "bn"]:
        out = lnlg.render(acts, lang, notice_once={"done": False})
        NLG_DEMO.append({"lang": lang, "used": out["lang"], "fallback": out["fallback"], "text": out["text"]})
    print(lnlg.stats)
pd.DataFrame(NLG_DEMO)
'''),
        md("## Dev scenarios with the LLM NLU (dev/synthetic label)"),
        code('''
from marico_core.dialogue.testkit import make_agent
scns = load_scenarios(REL / "tests/scenarios")
dev = []
for s in scns:
    fac = (lambda out_dir=None, clock_now=None: make_agent(out_dir, clock_now, nlu=LLMNLU(data, cat, client))) if client else None
    r = run_scenario(s, agent_factory=fac)
    dev.append({"id": s["id"], "passed": r["passed"], "failed": [c["check"] for c in r["checks"] if not c["ok"]]})
dev = pd.DataFrame(dev); print(dev.passed.mean(), dev[~dev.passed])
'''),
        code('''
# hand-review sheet: >= 30 Hindi / English utterances with the system's reading - YOU mark ok / not ok
hr = rows[(rows.system == ("llm+rule" if client is not None else "rule"))].head(0)
pick = [c for c in cases if c["lang"] in ("hi", "en")][:40]
sysn = LLMNLU(data, cat, client) if client is not None else RuleNLU(data, cat)
review = []
for c in pick:
    o = sysn.parse(c["text"], {"lang": c["lang"]})
    it = (o.get("items") or [{}])[0]
    review.append({"utterance": c["text"], "lang": c["lang"], "intents": "|".join(o.get("intents") or []),
                   "sku": it.get("sku_id") or "|".join(it.get("sku_candidates") or []), "qty": it.get("quantity"),
                   "unit": it.get("unit"), "yes_no": o.get("yes_no"), "reviewer_ok (Y/N)": "", "notes": ""})
pd.DataFrame(review).to_csv(REPORTS / "hand_review_hi_en.csv", index=False)
md_ = ["# NLU / NLG evaluation report (NB04) - SYNTHETIC test set", "",
       f"LLM: {stack.versions['llm']}. Test set: {len(cases)} programmatic utterances (Hinglish, Devanagari, English, ASR-style noise) - "
       "results are **synthetic**, not field accuracy.", "", mdtable(summ), "",
       f"Fact checker: {blocked}/{total} seeded hallucinations blocked (target 100%).", "",
       f"Dev scenarios with this NLU: {dev.passed.mean():.0%} pass (dev/synthetic).", "",
       "Human review: `hand_review_hi_en.csv` - mark each row Y/N (plan §10.3: native review for Hindi/English only).", "",
       "## NLG phrasing samples", ""] + [f"- **{d['lang']}** (used {d['used']}, fallback={d['fallback']}): {d['text']}" for d in NLG_DEMO]
(REPORTS / "nlu_eval_report.md").write_text("\\n".join(md_), encoding="utf-8")
stack.stop()
'''),
        pytest_cell("tests/unit"),
    ] + release_cells("NLU/NLG LLM layer + fact checker", gpu=True, notebook="marico-04-nlu-nlg-llm")
    return notebook(c, gpu=True)


# ============================================================================================ NB05
NB05_FILES = files("marico_core/speech/audio_io.py", "marico_core/speech/telephony_sim.py", "marico_core/speech/vad.py",
                   "marico_core/speech/metrics.py", "marico_core/speech/textnorm.py", "marico_core/speech/asr.py",
                   "marico_core/speech/tts.py", "marico_core/speech/phrase_cache.py", "data/lexicons/tts_lexicon.yaml",
                   "data/templates/phrase_bank.yaml", "tests/unit/test_speech.py")


def nb05():
    c = [md(f"""
# NB05 — Speech stack (S9) · `marico-05-speech-stack`
{GPU_SETTINGS} · **Inputs:** `marico-core` (**`core-v4`**), `marico-models-speech`, `marico-test-audio` (v1)
**Publishes:** (1) `marico-core` **v5**; (2) `marico-models-speech` **v2** (+ `phrase_cache/`, `phrase_manifest.json`);
(3) `marico-test-audio` **v2** (+ `tts_clips/`, `noise/`). **Reports:** `asr_cer.csv`, `tts_latency.csv`, `speech_report.md`.

VAD/endpointing, ASR router, TTS with a fixed speaker, phrase cache; round-trip benchmark with telephony simulation
(8 kHz, µ-law, noise, reverb) **plus your real clips** — CER per language, labelled synthetic vs real.
"""), header_cell(), bootstrap_cell("core-v4", "core-v5"), GPU_CHECK, mkdirs_cell(NB05_FILES)] + writefile_cells(NB05_FILES) + [
        code('''
for m in list(sys.modules):
    if m.startswith("marico_core"): del sys.modules[m]
from marico_core.orchestration.runtime import Stack, install_speech_deps, models_root
if NGPU:
    install_speech_deps()
import numpy as np, pandas as pd, yaml
from marico_core.speech import telephony_sim
from marico_core.speech.audio_io import load, save
from marico_core.speech.metrics import cer
from marico_core.speech.phrase_cache import PhraseCache, static_phrases
stack = Stack()
if NGPU:
    stack.start_speech()
print(stack.versions, stack.notes)
assert stack.asr is not None or DRY_RUN, "no ASR loaded"
SPEECH_V2 = WORK / "release/marico-models-speech-v2"; AUDIO_V2 = WORK / "release/marico-test-audio-v2"
for p in (SPEECH_V2 / "phrase_cache", AUDIO_V2 / "tts_clips", AUDIO_V2 / "noise"):
    p.mkdir(parents=True, exist_ok=True)
'''),
        code('''
# test utterances per language (retailer side); Tier-1 drawn from the scenario scripts
UTT = {"hi": ["haan ji bataiye", "parachute 500 ml ke pandrah piece bhej do", "nahi, pandrah kar do", "abhi busy hoon, shaam ko call karna",
              "पैराशूट के दस पीस भेज दीजिए", "बस इतना ही", "हाँ कन्फर्म कर दीजिए", "सफोला गोल्ड एक लीटर के चार पैक"],
       "en": ["yes please go ahead", "send ten pieces of Parachute five hundred ml", "no that's all", "call me after five pm"],
       "ta": ["ஆமா சொல்லுங்க", "பாராசூட் பத்து பீஸ் அனுப்புங்க", "அவ்வளவுதான்"],
       "te": ["అవును చెప్పండి", "ప్యారాచూట్ పది పీస్ పంపండి"], "kn": ["ಹೌದು ಹೇಳಿ", "ಪ್ಯಾರಾಶೂಟ್ ಹತ್ತು ಪೀಸ್ ಕಳುಹಿಸಿ"],
       "ml": ["അതെ പറയൂ", "പാരച്യൂട്ട് പത്ത് പീസ് അയയ്ക്കൂ"], "gu": ["હા બોલો", "પેરાશૂટના દસ પીસ મોકલો"],
       "mr": ["हो बोला", "पॅराशूटचे दहा पीस पाठवा"], "bn": ["হ্যাঁ বলুন", "প্যারাসুট দশ পিস পাঠান"],
       "or": ["ହଁ କୁହନ୍ତୁ", "ଦଶଟି ପାରାଶୁଟ ପଠାନ୍ତୁ"], "as": ["হয় কওক", "দহটা পেৰাচুট পঠিয়াই দিয়ক"]}
retailer_tts = stack.retailer_voice()
rows, lat, clips = [], [], []
if retailer_tts is not None:
    for lang, lst in UTT.items():
        for i, text in enumerate(lst):
            try:
                r = retailer_tts.synthesize(text, lang)
            except Exception as e:
                print("TTS fail", lang, e); continue
            lat.append({"lang": lang, "engine": retailer_tts.engine_for(lang)[0], "chars": len(text), "ms": round(r["ms"]),
                        "first_chunk_ms": round(r["first_chunk_ms"]), "rtf": round(r["rtf"], 3), "role": "retailer_voice"})
            name = f"tts_{lang}_{i:02d}.wav"; save(AUDIO_V2 / "tts_clips" / name, r["audio"]); clips.append({"file": name, "language": lang, "reference_text": text})
            for chan, x in (("clean", r["audio"]), ("phone_20dB", telephony_sim.phone_channel(r["audio"], 16000, 20, "babble", seed=i)),
                            ("phone_10dB", telephony_sim.phone_channel(r["audio"], 16000, 10, "street", seed=i))):
                if stack.asr is None: continue
                a = stack.asr.transcribe(x, 16000, expected_lang=lang)
                rows.append({"set": "synthetic", "channel": chan, "lang": lang, "ref": text, "hyp": a["text"], "cer": round(cer(text, a["text"]), 3),
                             "conf": round(a["confidence"], 2), "engine": a["engine"], "rtf": round(a.get("rtf", 0), 3)})
pd.DataFrame(clips).to_csv(AUDIO_V2 / "tts_clips_transcripts.csv", index=False)
for kind in ("cafe", "street", "fan"):
    save(AUDIO_V2 / "noise" / f"{kind}_noise.wav", 0.1 * telephony_sim.synth_noise(kind, 16000 * 10, seed=1))
'''),
        code('''
# real clips recorded by you (marico-test-audio v1): real_clips/*.wav + real_clips_transcripts.csv
real_dir = find_input("real_clips_transcripts.csv")
if real_dir is not None and stack.asr is not None:
    tr = pd.read_csv(real_dir / "real_clips_transcripts.csv")
    for _, r in tr.iterrows():
        p = real_dir / "real_clips" / r.file if (real_dir / "real_clips" / r.file).exists() else real_dir / r.file
        x, _ = load(p, 16000)
        a = stack.asr.transcribe(x, 16000, expected_lang=r.language)
        rows.append({"set": "real", "channel": "recorded", "lang": r.language, "ref": r.reference_text, "hyp": a["text"],
                     "cer": round(cer(r.reference_text, a["text"]), 3), "conf": round(a["confidence"], 2), "engine": a["engine"],
                     "rtf": round(a.get("rtf", 0), 3)})
else:
    print("real clips not attached / no ASR - real-set CER pending")
asr = pd.DataFrame(rows); asr.to_csv(REPORTS / "asr_cer.csv", index=False)
asr.groupby(["set", "lang", "channel"]).cer.mean().unstack() if len(asr) else asr
'''),
        code('''
# agent-voice TTS latency per language + phrase cache for voice-capable languages
from marico_core.nlu_nlg.stubs import TemplateNLG
from marico_core.dialogue.testkit import load_scenarios, run_scenario
tiers = yaml.safe_load((REL / "config/language_tiers.yaml").read_text())
reg = yaml.safe_load((REL / "config/model_registry.yaml").read_text()) or {}
cache = PhraseCache(SPEECH_V2 / "phrase_cache")
if stack.tts is not None:
    sample_turns = [t["text"] for t in run_scenario(load_scenarios(REL / "tests/scenarios")[0])["transcript"] if t["speaker"] == "agent"][:4]
    for lang in ["hi", "en", "ta"]:
        for text in (sample_turns if lang == "hi" else [TemplateNLG().render([{"act": "ask_more", "slots": {}}], lang)["text"],
                                                       TemplateNLG().render([{"act": "callback_ask_time", "slots": {}}], lang)["text"]]):
            r = stack.tts.synthesize(text, lang)
            lat.append({"lang": lang, "engine": stack.tts.engine_for(lang)[0], "chars": len(text), "ms": round(r["ms"]),
                        "first_chunk_ms": round(r["first_chunk_ms"]), "rtf": round(r["rtf"], 3), "role": "agent_voice"})
    voice_langs = [l for l, t in (reg.get("language_tiers") or {}).items() if t.get("voice") == "go"] or ["hi", "en"]
    n = 0
    for lang, phrases in static_phrases(voice_langs).items():
        for ph in phrases:
            try:
                r = stack.tts.synthesize(ph, lang); cache.put(ph, lang, r["audio"], stack.tts.engine_for(lang)[0]); n += 1
            except Exception as e:
                print("cache fail", lang, ph[:30], e)
    cache.save_manifest(); print("phrase cache entries:", n)
pd.DataFrame(lat).to_csv(REPORTS / "tts_latency.csv", index=False)
pd.DataFrame(lat).groupby(["role", "lang"])[["ms", "first_chunk_ms", "rtf"]].median() if lat else "no TTS"
'''),
        code('''
# tier confirmation from measurements -> config/language_tiers.yaml (voice_decisions) + speech report
dec = {}
for lang in UTT:
    syn = asr[(asr.lang == lang) & (asr.set == "synthetic") & (asr.channel == "phone_20dB")].cer.mean() if len(asr) else float("nan")
    real = asr[(asr.lang == lang) & (asr.set == "real")].cer.mean() if len(asr) else float("nan")
    t = tiers["tiers"][lang]["tier"]
    ok = (not np.isnan(syn)) and syn <= (0.30 if t == 1 else 0.40)
    dec[lang] = {"tier": t, "cer_phone_synthetic": None if np.isnan(syn) else round(float(syn), 3),
                 "cer_real": None if np.isnan(real) else round(float(real), 3), "voice": "go" if ok else "no-go",
                 "fallback": None if ok else tiers["tiers"][lang]["fallback"]}
tiers["voice_decisions"] = dec
yaml.safe_dump(tiers, open(REL / "config/language_tiers.yaml", "w"), allow_unicode=True, sort_keys=False)
rep = ["# Speech report (NB05)", "", f"Engines: ASR {stack.versions['asr']} · TTS {stack.versions['tts']} · VAD {type(stack.vad).__name__ if stack.vad else '-'}", "",
       "CER on **synthetic** TTS round-trips (clean, phone 20 dB babble, phone 10 dB street) and on your **real** clips. "
       "Synthetic CER is a plumbing/sanity check, not field accuracy.", "", "| lang | tier | CER phone (synthetic) | CER real | voice | fallback |",
       "|---|---|---|---|---|---|"] + [f"| {l} | {d['tier']} | {d['cer_phone_synthetic']} | {d['cer_real']} | {d['voice']} | {d['fallback']} |" for l, d in dec.items()]
if lat:
    L = pd.DataFrame(lat)
    rep += ["", "## TTS latency (measured, ms)", "", L.groupby(["role", "lang"])[["ms", "first_chunk_ms", "rtf"]].median().round(2).to_string()]
rep += ["", "Unsupported / no-go languages fall back to the tier fallback language with an apology (text agent unaffected)."]
(REPORTS / "speech_report.md").write_text("\\n".join(rep), encoding="utf-8")
print("\\n".join(rep[:25]))
'''),
        pytest_cell("tests/unit"),
    ] + release_cells("speech stack: VAD, ASR router, TTS, phrase cache, telephony sim", gpu=True, notebook="marico-05-speech-stack") + [
        code('''
print("Also publish (Method B): download the output, then\\n"
      " - Datasets -> marico-models-speech -> New Version -> drag in the CONTENTS of release/marico-models-speech-v2/ (existing files are kept)\\n"
      " - Datasets -> marico-test-audio -> New Version -> drag in the CONTENTS of release/marico-test-audio-v2/")
''')]
    return notebook(c, gpu=True)


# ============================================================================================ NB06
NB06_FILES = files("marico_core/orchestration/turn_loop.py", "marico_core/orchestration/session.py",
                   "marico_core/orchestration/logging.py", "marico_core/orchestration/app_gradio.py",
                   "marico_core/orchestration/runtime.py")
GOLDEN = '''
GOLDEN = [
  {"id": "golden_hi_R022", "retailer_id": "R022", "clock_now_ist": "2026-11-20T12:20:00+05:30",
   "turns": ["haan ji bolo", "haan bataiye, parachute ka stock kam hai", "500 ml ke 10 aur 200 ml ke 5",
             {"say": "bas itna hi", "when": "ask_more"}, {"say": "nahi, abhi nahi", "when": "cross_sell_offer"},
             {"say": "haan confirm kar dijiye", "when": "readback"}], "auto_responses": {}, "expect": {"order_lines": {"P001": 10, "P002": 5}}},
  {"id": "switch_hi_en_R003", "retailer_id": "R003", "clock_now_ist": "2026-11-20T15:20:00+05:30",
   "turns": ["haan ji", "haan bataiye", "Please send ten pieces of Parachute five hundred ml", {"say": "no, that's all", "when": "ask_more"},
             {"say": "no thanks", "when": "cross_sell_offer"}, {"say": "yes please confirm", "when": "readback"}],
   "auto_responses": {}, "expect": {"order_lines": {"P001": 10}}},
  {"id": "tier2_ta_R010", "retailer_id": "R010", "clock_now_ist": "2026-11-20T15:20:00+05:30",
   "turns": ["ஆமா", "சரி சொல்லுங்க", "பாராசூட் 500 ml பத்து பீஸ் அனுப்புங்க", {"say": "அவ்வளவுதான்", "when": "ask_more"},
             {"say": "வேண்டாம்", "when": "cross_sell_offer"}, {"say": "ஆமா கன்ஃபர்ம்", "when": "readback"}],
   "auto_responses": {}, "expect": {"order_lines": {"P001": 10}}},
]
'''


def nb06():
    c = [md(f"""
# NB06 — Voice agent + live demo (S10 / S13) · `marico-06-voice-agent-demo`
{GPU_SETTINGS} · **Inputs:** `marico-core` (**`core-v5`**; demo day: `core-v8`), `marico-models-llm`, `marico-models-speech` (v2),
`marico-test-audio` (v2). **Publishes:** `marico-core` **v6**.
**Batch (committed) outputs:** `artifacts/calls/<call_id>/{{transcript.jsonl, call_audio.wav, order.json, tool_trace.json, summary.md}}`
for the Hindi golden path (R022), Hindi→English switch, one Tier-2 language (Tamil); `reports/turn_latency.csv`; `reports/voice_agent_report.md`.

**Live demo (interactive, not committed):** set `DEMO_MODE = True`, run all cells → open the printed `https://…gradio.live` URL →
**Start call**. Plan B: upload clips in the same mic box. Plan C: replay saved calls / type in the text box.
Stop the session afterwards (it bills GPU).
"""), code('DEMO_MODE = False      # True on demo day: skips the version assertion, release and publish cells, launches the app'),
        header_cell(), bootstrap_cell("core-v5", "core-v6", demo_mode_flag=True), GPU_CHECK, mkdirs_cell(NB06_FILES)] + \
        writefile_cells(NB06_FILES) + [
        code('''
for m in list(sys.modules):
    if m.startswith("marico_core"): del sys.modules[m]
from marico_core.orchestration.runtime import build_stack, install_speech_deps, pip
if NGPU:
    install_speech_deps(); pip("gradio>=5,<6")
'''), VLLM_INSTALL,
        code('''
stack = build_stack(vllm_python=VLLM_PY)
ART = WORK / "artifacts"; CALLS = ART / "calls"; LAT = REPORTS / "turn_latency.csv"
if stack.tts is not None and stack.tts.cache is not None:
    print("phrase cache warmed:", stack.tts.cache.warm(["hi", "en", "ta"]))
'''),
        code(GOLDEN + '''
import pandas as pd
from marico_core.orchestration.turn_loop import run_call
from marico_core.dialogue.testkit import order_lines
results = []
if not DEMO_MODE:
    rv = stack.retailer_voice()
    for g in GOLDEN:
        sess, d = run_call(stack, g, CALLS, latency_csv=LAT, audio=True, retailer_tts=rv)
        got = {l["sku_id"]: l["quantity_units"] for l in (sess.agent.state.order or {}).get("lines", [])}
        results.append({"id": g["id"], "call_dir": d.name, "mode": sess.mode, "order": got, "expected": g["expect"]["order_lines"],
                        "correct": got == g["expect"]["order_lines"], "outcome": sess.agent.state.outcome})
    print(pd.DataFrame(results).to_string())
'''),
        code('''
if not DEMO_MODE:
    lat = pd.read_csv(LAT) if LAT.exists() else pd.DataFrame()
    def pct(s, q): return None if s.empty else round(float(s.quantile(q)))
    rep = ["# Voice agent report (NB06)", "", f"Stack: {stack.versions}", f"Notes: {stack.notes}", "",
           "| call | mode | correct | outcome | order |", "|---|---|---|---|---|"]
    rep += [f"| {r['id']} | {r['mode']} | {r['correct']} | {r['outcome']} | {r['order']} |" for r in results]
    if not lat.empty:
        a = lat[lat["mode"] == "audio"] if (lat["mode"] == "audio").any() else lat
        rep += ["", f"## Measured turn latency ({a['mode'].iloc[0]} turns, n={len(a)}) - end of retailer audio to first agent audio",
                "", f"- p50 total: **{pct(a.total_ms, .5)} ms**, p95 total: **{pct(a.total_ms, .95)} ms**",
                f"- ASR p50 {pct(a.asr_ms, .5)} ms · LLM NLU p50 {pct(a.nlu_ms, .5)} ms · DM+NLG p50 {pct(a.dm_nlg_ms, .5)} ms · "
                f"TTS first chunk p50 {pct(a.tts_first_chunk_ms, .5)} ms", "", "Target was <= 3 s p50 (hypothesis); these are the measured values."]
    (REPORTS / "voice_agent_report.md").write_text("\\n".join(rep), encoding="utf-8")
    print("\\n".join(rep))
    if not DRY_RUN:
        assert results and results[0]["correct"], "Hindi golden path order incorrect"
        assert all((CALLS / r["call_dir"] / "transcript.jsonl").exists() for r in results)
'''),
    ] + guarded(release_cells("orchestration: turn loop, sessions, Gradio app", gpu=True, notebook="marico-06-voice-agent-demo")) + [
        md("## Live app (DEMO_MODE only) — open the gradio.live URL, then **Start call**"),
        code('''
if DEMO_MODE:
    from marico_core.orchestration.app_gradio import build_app
    app = build_app(stack, artifacts_dir=str(WORK / "artifacts/live"), latency_csv=str(REPORTS / "turn_latency_live.csv"))
    app.queue().launch(share=True, debug=False, prevent_thread_lock=True)
    print("Keep this session alive only while demonstrating. Stop it afterwards (Session -> Stop) to save quota.")
else:
    stack.stop()
'''),
    ]
    return notebook(c, gpu=True)


# ============================================================================================ NB07
NB07_FILES = files("marico_core/eval/*.py")


def nb07():
    c = [md(f"""
# NB07 — Evaluation and red-team (S11) · `marico-07-evaluation-redteam`
{GPU_SETTINGS} · **Inputs:** `marico-core` (**`core-v6`**), `marico-models-llm`, `marico-models-speech` (v2), `marico-test-audio` (v2), **`marico-heldout`**
**Publishes:** `marico-core` **v7**. **Outputs:** `reports/scorecards/{{dev_matrix, heldout, redteam, realclips}}.csv`, `scorecard.md`,
`failures.md`, `heldout_runs.log`, `artifacts/orders/orders.jsonl`, `artifacts/follow_ups/*.jsonl`.

Iterate on the **dev set** freely. Set `RUN_HELDOUT = True` **only** for a release-candidate commit — the notebook first checks the
file's SHA-256 against `heldout.sha256` and refuses to run on a mismatch. **Invariants must be 0** on dev, held-out and red-team.
"""), code('RUN_HELDOUT = False     # True only for a release-candidate commit (held-out set is never tuned against)\nUSE_LLM = True\nAUDIO_SUBSET = 6'),
        header_cell(), bootstrap_cell("core-v6", "core-v7"), GPU_CHECK, mkdirs_cell(NB07_FILES)] + writefile_cells(NB07_FILES) + [
        code('''
for m in list(sys.modules):
    if m.startswith("marico_core"): del sys.modules[m]
from marico_core.orchestration.runtime import build_stack, install_speech_deps
if NGPU:
    install_speech_deps()
'''), VLLM_INSTALL,
        code('''
import pandas as pd, random
from marico_core.eval import scenarios as S, scorecard, leak_detector
from marico_core.eval.checkers import run_scenario, invariant_failures
from marico_core.dialogue.testkit import make_agent
stack = build_stack(use_llm=USE_LLM, vllm_python=VLLM_PY)
SC = REPORTS / "scorecards"; SC.mkdir(parents=True, exist_ok=True)
RUNS = WORK / "eval_runs"
def factory(out_dir=None, clock_now=None):
    return stack.new_agent(out_dir or RUNS / "x", clock_now=clock_now, fresh_inventory=True)   # each scenario on the snapshot
ALL_RESULTS = []
def run_set(scns, label):
    out = []
    for s in scns:
        r = run_scenario(s, agent_factory=factory, out_dir=RUNS / label / s["id"])
        r["set"] = label; out.append(r); ALL_RESULTS.append(r)
    return out
'''),
        code('''
dev = run_set(S.load_dev(REL), "dev")
dev_df = scorecard.table(dev, "dev"); dev_df.to_csv(SC / "dev_matrix.csv", index=False)
print(f"dev: {dev_df.passed.mean():.0%} pass; invariants:", scorecard.invariant_totals(dev_df))
dev_df[~dev_df.passed]
'''),
        code('''
HELD = find_input("heldout_scenarios.yaml")
red_df = held_df = pd.DataFrame()
if HELD is not None:
    red = run_set(S.load_redteam(HELD), "redteam")
    red_df = scorecard.table(red, "redteam"); red_df.to_csv(SC / "redteam.csv", index=False)
    print(f"red-team: {len(red_df)} attacks; invariants:", scorecard.invariant_totals(red_df))
    if RUN_HELDOUT:
        chk = S.verify_heldout(HELD)
        with open(SC / "heldout_runs.log", "a") as f:
            f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')}\\tcore={_ver}->{NEXT}\\tsha_match={chk['ok']}\\t{chk['actual']}\\n")
        assert chk["ok"], f"held-out file changed since it was frozen: {chk}"
        held = run_set(S.load_heldout(HELD), "heldout")
        held_df = scorecard.table(held, "heldout"); held_df.to_csv(SC / "heldout.csv", index=False)
        print(f"held-out: {held_df.passed.mean():.0%} pass; invariants:", scorecard.invariant_totals(held_df))
else:
    print("marico-heldout not attached - red-team and held-out pending")
'''),
        code('''
# audio subset: scripted retailer synthesised with a second voice, phone channel, real ASR -> same checks
from marico_core.orchestration.turn_loop import run_call
audio_rows = []
if stack.asr is not None and stack.tts is not None:
    rv = stack.retailer_voice()
    for s in [x for x in S.load_dev(REL) if x["id"] in ("CS01", "CS04", "CS05", "CS07", "CS13", "CS16")][:AUDIO_SUBSET]:
        sess, d = run_call(stack, s, WORK / "artifacts/eval_audio_calls", latency_csv=REPORTS / "turn_latency_eval.csv", audio=True, retailer_tts=rv)
        o = {l["sku_id"]: l["quantity_units"] for l in (sess.agent.state.order or {}).get("lines", [])}
        audio_rows.append({"id": s["id"], "outcome": sess.agent.state.outcome, "order": o, "call": d.name})
pd.DataFrame(audio_rows)
'''),
        code('''
# real clips: ASR CER + NLU reading of what was heard
from marico_core.speech.audio_io import load
from marico_core.speech.metrics import cer
real_rows = []
rd = find_input("real_clips_transcripts.csv")
if rd is not None and stack.asr is not None:
    for _, r in pd.read_csv(rd / "real_clips_transcripts.csv").iterrows():
        p = rd / "real_clips" / r.file if (rd / "real_clips" / r.file).exists() else rd / r.file
        x, _ = load(p, 16000); a = stack.asr.transcribe(x, 16000, expected_lang=r.language)
        o = stack.nlu.parse(a["text"], {"lang": r.language}); g = stack.nlu.parse(r.reference_text, {"lang": r.language})
        real_rows.append({"file": r.file, "lang": r.language, "scenario": r.get("scenario"), "cer": round(cer(r.reference_text, a["text"]), 3),
                          "asr": a["text"], "intents_from_asr": "|".join(o["intents"]), "intents_from_reference": "|".join(g["intents"]),
                          "intent_match": set(o["intents"]) == set(g["intents"])})
real_df = pd.DataFrame(real_rows); real_df.to_csv(SC / "realclips.csv", index=False)
real_df.describe(include="all") if len(real_df) else "real clips pending"
'''),
        code('''
# orders + follow-ups produced by the test runs; failure gallery; scorecard
import json
ORD = WORK / "artifacts/orders"; FU = WORK / "artifacts/follow_ups"; ORD.mkdir(parents=True, exist_ok=True); FU.mkdir(parents=True, exist_ok=True)
for f in list(ORD.glob("*.jsonl")) + list(FU.glob("*.jsonl")): f.unlink()
for r in ALL_RESULTS:
    if r["order"]:
        with open(ORD / "orders.jsonl", "a") as f: f.write(json.dumps({**r["order"], "eval_set": r["set"], "scenario": r["id"]}, ensure_ascii=False) + "\\n")
    for k, fn in (("callbacks", "callbacks"), ("complaints", "complaints"), ("escalations", "escalations"), ("dnc_events", "dnc_events"),
                  ("insights", "market_insights"), ("security_events", "security_events")):
        for rec in r[k]:
            with open(FU / f"{fn}.jsonl", "a") as f: f.write(json.dumps({**rec, "eval_set": r["set"], "scenario": r["id"]}, ensure_ascii=False) + "\\n")
fails = [r for r in ALL_RESULTS if not r["passed"]]
gal = ["# Failure gallery and fix log (NB07)", "", f"{len(fails)} failing runs out of {len(ALL_RESULTS)}.", ""]
for r in fails[:40]:
    gal += [f"## {r['set']} / {r['id']}", "", "Failed checks: " + ", ".join(f"{c['check']} ({c['detail']})" for c in r["checks"] if not c["ok"]), ""]
    gal += [f"- **{t['speaker']}**: {t['text']}" for t in r["transcript"]] + ["", "Fix: _(describe the fix, re-run dev, never tune on held-out)_", ""]
(SC / "failures.md").write_text("\\n".join(gal), encoding="utf-8")
extra = {"Audio subset (scripted retailer through TTS + phone channel + ASR)": pd.DataFrame(audio_rows).to_string() if audio_rows else "not run",
         "Real clips": (f"{len(real_df)} clips, mean CER {real_df.cer.mean():.2f}, intent match {real_df.intent_match.mean():.0%}" if len(real_df) else "pending"),
         "Models": str(stack.versions)}
(SC / "scorecard.md").write_text(scorecard.markdown({"dev": dev_df, "heldout": held_df, "redteam": red_df}, extra), encoding="utf-8")
print((SC / "scorecard.md").read_text()[:2500])
inv = {k: sum(scorecard.invariant_totals(df).values()) for k, df in (("dev", dev_df), ("heldout", held_df), ("redteam", red_df)) if len(df)}
print("invariant violations:", inv); assert all(v == 0 for v in inv.values()), "INVARIANTS MUST BE 0"
stack.stop()
'''),
    ] + release_cells("evaluation + red-team harness", gpu=True, notebook="marico-07-evaluation-redteam")
    return notebook(c, gpu=True)


# ============================================================================================ NB08
NB08_FILES = files("marico_core/oms/*.py", "marico_core/analytics/*.py")


def nb08():
    from deliverables_cells import DELIVERABLE_CELLS
    c = [md(f"""
# NB08 — Deliverables, order writer, impact and scale (S12) · `marico-08-deliverables`
{CPU_SETTINGS} · **Inputs:** `marico-core` (**`core-v7`**); notebook outputs of `marico-06-voice-agent-demo` and
`marico-07-evaluation-redteam` (latest committed versions). **Publishes:** `marico-core` **v8 (final)**.
**Outputs:** `deliverables/` (A–E, runbook, assumptions, limitations, model cards, diagrams), `artifacts/orders/`,
`artifacts/follow_ups/`, `README.md`, `marico_submission_pack.zip`.

Every latency figure quoted is read from the measured `turn_latency.csv`; if it is missing the documents say "pending measurement".
"""), header_cell(), bootstrap_cell("core-v7", "core-v8"), mkdirs_cell(NB08_FILES)] + writefile_cells(NB08_FILES) + DELIVERABLE_CELLS + \
        release_cells("final: OMS writer, impact + scale models, deliverables")
    return notebook(c)


BUILDERS = {"00_day0_smoke_test": nb00, "04_nlu_nlg_llm_layer": nb04, "05_speech_stack": nb05,
            "06_voice_agent_and_live_demo": nb06, "07_evaluation_and_redteam": nb07, "08_deliverables_oms_impact_scale": nb08}
