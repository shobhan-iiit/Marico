"""Builds the full agent stack from config/model_registry.yaml (NB00 decision record).

GPU layout (plan §4.1/4.2): LLM served by vLLM in a SUBPROCESS pinned to GPU 1 (isolated venv), ASR + TTS on GPU 0
in this kernel. SINGLE_GPU=True puts everything on GPU 0 with the 3B fallback LLM. Every component degrades
gracefully: no LLM -> rule NLU + template NLG; no ASR/TTS -> text mode (stubs).
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from typing import Dict, Optional

import yaml

from ..config import cfg_path, find_all_inputs

VENV = "/tmp/vllm-venv"


def load_registry() -> dict:
    p = cfg_path("config", "model_registry.yaml")
    reg = yaml.safe_load(p.read_text()) if p.exists() else {}
    return reg if isinstance(reg, dict) else {}


def models_root(group: str) -> Optional[pathlib.Path]:
    """Locate the marico-models-llm / marico-models-speech dataset by its prefetch manifest."""
    for d in find_all_inputs("prefetch_manifest.json"):
        try:
            if json.loads((d / "prefetch_manifest.json").read_text()).get("group") == group:
                return d
        except Exception:
            continue
    return None


def gpu_count() -> int:
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


def pip(*args, quiet=True) -> int:
    cmd = [sys.executable, "-m", "pip", "install"] + (["-q"] if quiet else []) + list(args)
    return subprocess.run(cmd).returncode


def install_vllm(spec: str = "vllm", venv: str = VENV, wheels_dir: Optional[str] = None) -> str:
    """Install vLLM into an isolated venv (keeps the kernel's torch/transformers untouched). Returns its python."""
    py = f"{venv}/bin/python"
    if pathlib.Path(py).exists() and subprocess.run([py, "-c", "import vllm"], capture_output=True).returncode == 0:
        return py
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=False)
    uv = shutil.which("uv")
    if uv:
        subprocess.run([uv, "venv", venv, "--python", sys.executable, "--seed"], check=True)
        args = [uv, "pip", "install", "--python", py]
    else:
        subprocess.run([sys.executable, "-m", "venv", venv], check=True)
        args = [py, "-m", "pip", "install", "-q"]
    if wheels_dir:
        args += ["--no-index", "--find-links", wheels_dir]
    subprocess.run(args + [spec, "requests"], check=True)
    print(f"vLLM installed in {time.time() - t0:.0f}s -> {py}")
    return py


def install_speech_deps() -> None:
    pip("faster-whisper", "silero-vad", "soundfile")
    pip("git+https://github.com/huggingface/parler-tts.git")
    pip("onnxruntime-gpu")          # IndicConformer remote code runs on onnxruntime


class Stack:
    def __init__(self):
        self.registry = load_registry()
        self.llm_client = None
        self.llm_server = None
        self.asr = None
        self.tts = None
        self.vad = None
        self.nlu = None
        self.nlg = None
        self.inventory = None
        self.data = None
        self.versions = {"llm": "rule-nlu", "asr": "none(text)", "tts": "none(text)"}
        self.notes = []

    # ------------------------------------------------------------------------------------------
    def start_llm(self, single_gpu: bool = False, vllm_python: Optional[str] = None, prefer: str = "default") -> bool:
        from ..nlu_nlg.llm_client import TransformersClient, VLLMServer
        reg = self.registry.get("llm", {})
        root = models_root("llm")
        if root is None:
            self.notes.append("marico-models-llm not attached -> rule NLU")
            return False
        order = ["fallback"] if single_gpu else [prefer, "fallback"]
        serving = self.registry.get("serving", {})
        gpu = "0" if single_gpu else str(serving.get("gpu_llm", "1"))
        for role in dict.fromkeys(order):
            m = reg.get(role) or {}
            name = m.get("name") or ("qwen2.5-7b-instruct-awq" if role == "default" else "qwen2.5-3b-instruct-awq")
            path = root / name
            if not path.exists():
                self.notes.append(f"{name} missing in {root}")
                continue
            if m.get("serving", "vllm") == "vllm" and m.get("status", "ok") != "fail":
                try:
                    srv = VLLMServer(str(path), python=vllm_python or serving.get("vllm_python") or sys.executable, gpu=gpu,
                                     max_model_len=int(m.get("max_model_len", 4096)),
                                     gpu_memory_utilization=float(m.get("gpu_memory_utilization", 0.40 if single_gpu else 0.85)),
                                     quantization=m.get("quantization", "awq"))
                    secs = srv.start()
                    self.llm_server, self.llm_client = srv, srv.client()
                    self.versions["llm"] = f"{name} (vLLM, GPU{gpu}, ready in {secs:.0f}s)"
                    return True
                except Exception as e:
                    self.notes.append(f"vLLM {name} failed: {str(e)[:300]}")
            try:
                os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
                self.llm_client = TransformersClient(str(path), device=f"cuda:{gpu if gpu_count() > 1 else 0}")
                self.versions["llm"] = f"{name} (transformers)"
                return True
            except Exception as e:
                self.notes.append(f"transformers {name} failed: {str(e)[:300]}")
        return False

    def start_speech(self) -> None:
        from ..speech.asr import ASRRouter, IndicConformerASR, WhisperASR
        from ..speech.phrase_cache import PhraseCache
        from ..speech.tts import MMSTTS, ParlerTTS, TTSRouter
        from ..speech.vad import make_vad
        root = models_root("speech")
        self.vad = make_vad()
        if root is None:
            self.notes.append("marico-models-speech not attached -> text mode")
            return
        reg = self.registry
        indic = whisper = None
        if (root / "indic-conformer-600m-multilingual").exists() and reg.get("asr", {}).get("indic", {}).get("status", "ok") != "fail":
            try:
                indic = IndicConformerASR(str(root / "indic-conformer-600m-multilingual"), device="cuda")
            except Exception as e:
                self.notes.append(f"IndicConformer failed: {str(e)[:200]}")
        if (root / "faster-whisper-large-v3-turbo").exists():
            try:
                whisper = WhisperASR(str(root / "faster-whisper-large-v3-turbo"), device="cuda", compute_type="float16")
            except Exception as e:
                self.notes.append(f"faster-whisper failed: {str(e)[:200]}")
        if indic or whisper:
            self.asr = ASRRouter(indic, whisper)
            self.versions["asr"] = self.asr.name
        engines = {}
        if (root / "indic-parler-tts").exists() and reg.get("tts", {}).get("parler", {}).get("status", "ok") != "fail":
            try:
                tokp = root / "flan-t5-large-tokenizer"
                engines["parler"] = ParlerTTS(str(root / "indic-parler-tts"), str(tokp) if tokp.exists() else None)
            except Exception as e:
                self.notes.append(f"Parler-TTS failed: {str(e)[:200]}")
        if (root / "mms-tts").exists():
            try:
                engines["mms"] = MMSTTS(str(root / "mms-tts"))
            except Exception as e:
                self.notes.append(f"MMS-TTS failed: {str(e)[:200]}")
        if engines:
            routes = dict(reg.get("tts", {}).get("per_language") or {})
            routes.setdefault("default", "parler" if "parler" in engines else "mms")
            cache_dir = root / "phrase_cache"
            self.tts = TTSRouter(engines, routes, cache=PhraseCache(cache_dir) if cache_dir.exists() else None)
            self.versions["tts"] = self.tts.name

    def retailer_voice(self):
        """Second voice (different speaker, no phrase cache) to synthesise scripted retailer turns."""
        from ..speech.tts import RETAILER_SPEAKERS, TTSRouter
        if self.tts is None:
            return None
        return TTSRouter(self.tts.engines, self.tts.routes, cache=None, speakers=RETAILER_SPEAKERS)

    def build_language(self) -> None:
        from ..catalog_search import CatalogSearch
        from ..factory import shared_data
        from ..inventory import WorkingInventory
        from ..nlu_nlg.nlg import LLMNLG
        from ..nlu_nlg.nlu import LLMNLU
        from ..nlu_nlg.stubs import RuleNLU, TemplateNLG
        self.data = shared_data()
        cat = CatalogSearch(self.data)
        if self.llm_client is not None:
            self.nlu = LLMNLU(self.data, cat, self.llm_client)
            self.nlg = LLMNLG(self.data, self.llm_client, paraphrase=False, translate=True)
        else:
            self.nlu, self.nlg = RuleNLU(self.data, cat), TemplateNLG(self.data)
        self.inventory = WorkingInventory(self.data)         # one inventory per app session (shared reservations)

    def new_agent(self, out_dir, clock_now: Optional[str] = None, running_clock: bool = False, fresh_inventory: bool = False):
        from ..dialogue.manager import DialogueManager
        from ..factory import make_tools
        from .clock import Clock
        clock = Clock(clock_now, running=running_clock)
        from ..inventory import WorkingInventory
        inv = WorkingInventory(self.data) if fresh_inventory else self.inventory
        tools = make_tools(out_dir, clock=clock.now, data=self.data, model_versions=self.versions, inventory=inv)
        return DialogueManager(tools, self.nlu, self.nlg, clock=clock)

    def stop(self) -> None:
        if self.llm_server:
            self.llm_server.stop()


def build_stack(use_llm: bool = True, use_speech: bool = True, single_gpu: Optional[bool] = None,
                vllm_python: Optional[str] = None) -> Stack:
    s = Stack()
    n = gpu_count()
    if single_gpu is None:
        single_gpu = bool(s.registry.get("serving", {}).get("single_gpu", False)) or n == 1
    if use_llm and n > 0:
        s.start_llm(single_gpu=single_gpu, vllm_python=vllm_python)
    if use_speech and n > 0:
        s.start_speech()
    s.build_language()
    print("stack:", json.dumps(s.versions, indent=1), "\nnotes:", *s.notes, sep="\n")
    return s
