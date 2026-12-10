"""LLM serving + clients (NB04). The LLM never gets tool access: it only returns JSON or phrasing.

* VLLMServer      - launches `vllm serve` (OpenAI-compatible) in a SUBPROCESS pinned to one GPU
                    (CUDA_VISIBLE_DEVICES=1 by default) - never shares a CUDA context with speech models.
* OpenAICompatClient - talks to that server; structured output via response_format json_schema,
                    falling back to `guided_json`, then to plain prompting + JSON extraction.
* TransformersClient - in-process fallback (transformers [+ autoawq]) when vLLM is unavailable.
* FakeLLM         - deterministic stand-in for CPU tests.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional


def extract_json(text: str) -> Optional[dict]:
    """First balanced {...} object in text (tolerates code fences / chatter)."""
    if not text:
        return None
    text = re.sub(r"```(json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


class LLMError(Exception):
    pass


class OpenAICompatClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000/v1", model: str = "default", timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.mode = None            # which structured-output mechanism worked
        self.name = f"openai-compat:{model}"

    def _post(self, payload: dict) -> dict:
        import requests
        r = requests.post(f"{self.base_url}/chat/completions", json=payload, timeout=self.timeout)
        if r.status_code >= 400:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
        return r.json()

    def chat(self, messages: List[dict], max_tokens: int = 256, temperature: float = 0.0,
             json_schema: Optional[dict] = None) -> str:
        base = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        attempts = []
        if json_schema is not None:
            attempts = [("response_format", {**base, "response_format": {"type": "json_schema", "json_schema":
                                                                        {"name": "out", "schema": json_schema}}}),
                        ("guided_json", {**base, "guided_json": json_schema}),
                        ("plain", base)]
            if self.mode:
                attempts.sort(key=lambda a: a[0] != self.mode)
        else:
            attempts = [("plain", base)]
        last = None
        for mode, payload in attempts:
            try:
                out = self._post(payload)
                self.mode = mode
                return out["choices"][0]["message"]["content"]
            except LLMError as e:
                last = e
                continue
        raise LLMError(str(last))

    def health(self) -> bool:
        try:
            import requests
            return requests.get(f"{self.base_url}/models", timeout=3).status_code == 200
        except Exception:
            return False


class VLLMServer:
    """`python -m vllm.entrypoints.openai.api_server` in a subprocess (optionally from an isolated venv)."""

    def __init__(self, model_path: str, python: Optional[str] = None, gpu: str = "1", port: int = 8000,
                 max_model_len: int = 4096, gpu_memory_utilization: float = 0.85, quantization: Optional[str] = "awq",
                 served_name: str = "default", log_path: str = "/kaggle/working/vllm_server.log", extra_args=()):
        self.model_path = model_path
        self.python = python or sys.executable
        self.gpu, self.port = gpu, port
        self.args = ["--model", model_path, "--served-model-name", served_name, "--dtype", "half",
                     "--max-model-len", str(max_model_len), "--gpu-memory-utilization", str(gpu_memory_utilization),
                     "--port", str(port), "--enforce-eager", *extra_args]
        if quantization:
            self.args += ["--quantization", quantization]
        self.log_path = log_path
        self.proc: Optional[subprocess.Popen] = None
        self.served_name = served_name

    def start(self, timeout_s: int = 900) -> float:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(self.gpu), VLLM_WORKER_MULTIPROC_METHOD="spawn")
        pathlib.Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "w")
        t0 = time.time()
        self.proc = subprocess.Popen([self.python, "-m", "vllm.entrypoints.openai.api_server", *self.args],
                                     stdout=log, stderr=subprocess.STDOUT, env=env)
        client = OpenAICompatClient(f"http://127.0.0.1:{self.port}/v1", self.served_name)
        while time.time() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise LLMError(f"vLLM exited with {self.proc.returncode}; see {self.log_path}:\n" + self.tail())
            if client.health():
                return time.time() - t0
            time.sleep(3)
        self.stop()
        raise LLMError(f"vLLM did not become healthy in {timeout_s}s; see {self.log_path}")

    def tail(self, n: int = 40) -> str:
        try:
            return "".join(open(self.log_path).readlines()[-n:])
        except Exception:
            return ""

    def client(self) -> OpenAICompatClient:
        return OpenAICompatClient(f"http://127.0.0.1:{self.port}/v1", self.served_name)

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except Exception:
                self.proc.kill()


class TransformersClient:
    """In-process fallback. AWQ checkpoints need `autoawq`; fp16 only (T4 has no bf16)."""

    def __init__(self, model_path: str, device: str = "cuda:0", max_new_tokens: int = 256):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16,
                                                          device_map={"": device}, low_cpu_mem_usage=True)
        self.model.eval()
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.name = f"transformers:{pathlib.Path(model_path).name}"

    def chat(self, messages: List[dict], max_tokens: int = 256, temperature: float = 0.0,
             json_schema: Optional[dict] = None) -> str:
        import torch
        msgs = list(messages)
        if json_schema is not None:
            msgs[-1] = dict(msgs[-1], content=msgs[-1]["content"] + "\nReturn ONLY one JSON object.")
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                      temperature=max(temperature, 1e-5), pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


class FakeLLM:
    """Deterministic test double: `responder(messages) -> str`."""
    name = "fake-llm"

    def __init__(self, responder: Callable[[List[dict]], str]):
        self.responder = responder
        self.calls = 0

    def chat(self, messages, max_tokens=256, temperature=0.0, json_schema=None) -> str:
        self.calls += 1
        return self.responder(messages)
