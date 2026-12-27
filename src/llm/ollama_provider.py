"""
SecureDoc AI — On-Premise Ollama Provider
Handles local LLM inference (e.g. Qwen 3.5) for air-gapped private deployments.
"""
import os
import json
import urllib.request
import time
from typing import Generator

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
_OLLAMA_CACHE = {"ts":0.0, "ok":False}
_OLLAMA_TTL_SECONDS = 15.0

def check_ollama_status(force:bool = False) -> bool:
    """Kiểm tra máy chủ Ollama on-premise có đang chạy hay không"""
    now = time.monotonic()
    if not force and (now - _OLLAMA_CACHE["ts"]) < _OLLAMA_TTL_SECONDS:
        return _OLLAMA_CACHE["ok"]
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", headers={"User-Agent": "SecureDoc-AI"})
        with urllib.request.urlopen(req, timeout=0.4) as resp:
            ok = resp.status == 200
    except Exception:
        ok = False
    _OLLAMA_CACHE["ts"] = now
    _OLLAMA_CACHE["ok"] = ok
    return ok


def _resolve_ollama_model(model: str = "") -> str:
    """Cho phép override model local (VD: OLLAMA_MODEL=hf.co/ryannguyenx-26/securedoc-vn-legal-qwen3.5-4b-gguf:Q5_K_M)."""
    clean_model = (model or "").strip()
    if clean_model.lower().startswith("ollama:"):
        clean_model = clean_model[7:].strip()
    env_override = os.getenv("OLLAMA_MODEL", "").strip()
    if env_override and clean_model in {"", "qwen3.5", "qwen3.5:latest", "qwen3.5:local"}:
        return env_override
    return clean_model or "qwen3.5:latest"


def call_ollama(prompt: str, model: str = "qwen3.5:latest", json_mode: bool = False) -> str:
    """Gọi mô hình nội bộ Ollama on-premise"""
    clean_model = _resolve_ollama_model(model)
    payload = {
        "model": clean_model,
        "prompt": prompt,
        "stream": False,
    }
    if json_mode:
        payload["format"] = "json"
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        return res.get("response", "")


def stream_ollama(prompt: str, model: str = "qwen3.5:latest") -> Generator[str, None, None]:
    """Stream token từ mô hình nội bộ Ollama on-premise"""
    clean_model = _resolve_ollama_model(model)
    payload = {
        "model": clean_model,
        "prompt": prompt,
        "stream": True,
    }
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        for line in resp:
            if line:
                chunk = json.loads(line.decode("utf-8"))
                text = chunk.get("response", "")
                if text:
                    yield text
