# src/llm/byok_provider.py — Multi-Provider BYOK LLM Caller & Streamer
"""
Gọi trực tiếp các nhà cung cấp LLM lớn bằng API Key riêng (BYOK) của từng người dùng:
- OpenAI (`https://api.openai.com/v1/chat/completions`)
- Anthropic Claude (`https://api.anthropic.com/v1/messages`)
- Google Gemini (`google-genai` SDK với api_key riêng)
- OpenRouter (`https://openrouter.ai/api/v1/chat/completions`)
- Custom OpenAI-Compatible Endpoint (DeepSeek, vLLM, Together, SiliconFlow...)
Tuyệt đối không ghi log API Key gốc của người dùng.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Generator
import httpx

from src.crypto_vault import detect_provider_from_key

logger = logging.getLogger("securedoc.byok")


def _friendly_byok_error(provider: str, model_id: str, exc: Exception) -> str:
    msg = str(exc)
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code in (401, 403):
            return f"API Key {provider.upper()} không hợp lệ hoặc không có quyền truy cập model `{model_id}` (HTTP {code}). Vui lòng kiểm tra lại trong Workspace Settings."
        if code == 404:
            return f"Không tìm thấy model `{model_id}` trên {provider.upper()} (HTTP 404). Vui lòng kiểm tra lại Model ID."
        if code == 429:
            return f"API Key {provider.upper()} đã chạm giới hạn quota/rate-limit (HTTP 429). Vui lòng kiểm tra số dư hoặc thử lại sau."
        return f"Nhà cung cấp {provider.upper()} trả lỗi HTTP {code} cho model `{model_id}`."
    lower = msg.lower()
    if "api_key" in lower or "permission" in lower or "unauthenticated" in lower or "401" in lower:
        return f"API Key {provider.upper()} không hợp lệ hoặc đã hết hạn. Vui lòng kiểm tra lại trong Workspace Settings."
    if "not found" in lower or "404" in lower:
        return f"Không tìm thấy model `{model_id}` trên {provider.upper()}. Vui lòng kiểm tra lại tên Model ID."
    return f"Không thể gọi model `{model_id}` ({provider.upper()}) bằng API Key cá nhân lúc này. Vui lòng kiểm tra lại key hoặc kết nối."


def _openai_endpoint(provider: str, base_url: str = "") -> str:
    if base_url and base_url.strip():
        clean = base_url.strip().rstrip("/")
        if clean.endswith("/chat/completions"):
            return clean
        return f"{clean}/chat/completions"
    if provider == "openrouter":
        return "https://openrouter.ai/api/v1/chat/completions"
    return "https://api.openai.com/v1/chat/completions"


def call_byok(prompt: str, byok: dict[str, Any], json_mode: bool = False) -> str:
    api_key = str(byok.get("api_key") or "").strip()
    base_url = str(byok.get("base_url") or "").strip()
    provider = str(byok.get("provider") or "").strip().lower() or detect_provider_from_key(api_key, base_url)
    model_id = str(byok.get("model_id") or "").strip()
    if not api_key or not model_id:
        raise RuntimeError("Thiếu API Key hoặc Model ID cho kết nối BYOK.")

    try:
        if provider == "gemini":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            cfg = types.GenerateContentConfig(response_mime_type="application/json") if json_mode else None
            resp = client.models.generate_content(model=model_id, contents=prompt, config=cfg)
            return resp.text or ""

        if provider == "anthropic":
            headers = {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            user_text = f"{prompt}\n\nRespond with valid JSON only." if json_mode else prompt
            payload = {
                "model": model_id,
                "max_tokens": 4096,
                "messages": [{"role": "user", "content": user_text}],
            }
            with httpx.Client(timeout=httpx.Timeout(120.0, connect=15.0)) as client:
                resp = client.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            blocks = data.get("content") or []
            return "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")

        # OpenAI / OpenRouter / Custom OpenAI-Compatible
        url = _openai_endpoint(provider, base_url)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if provider == "openrouter":
            headers["X-Title"] = "SecureDoc AI"
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        if json_mode and provider in ("openai", "openrouter"):
            payload["response_format"] = {"type": "json_object"}
        with httpx.Client(timeout=httpx.Timeout(120.0, connect=15.0)) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    except Exception as exc:
        logger.warning("BYOK call failed (%s / %s): %s", provider, model_id, type(exc).__name__)
        raise RuntimeError(_friendly_byok_error(provider, model_id, exc)) from exc


def stream_byok(prompt: str, byok: dict[str, Any]) -> Generator[str, None, None]:
    api_key = str(byok.get("api_key") or "").strip()
    base_url = str(byok.get("base_url") or "").strip()
    provider = str(byok.get("provider") or "").strip().lower() or detect_provider_from_key(api_key, base_url)
    model_id = str(byok.get("model_id") or "").strip()
    if not api_key or not model_id:
        raise RuntimeError("Thiếu API Key hoặc Model ID cho kết nối BYOK.")

    try:
        if provider == "gemini":
            from google import genai

            client = genai.Client(api_key=api_key)
            stream = client.models.generate_content_stream(model=model_id, contents=prompt)
            for chunk in stream:
                txt = getattr(chunk, "text", None)
                if txt:
                    yield txt
            return

        if provider == "anthropic":
            headers = {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            payload = {
                "model": model_id,
                "max_tokens": 4096,
                "stream": True,
                "messages": [{"role": "user", "content": prompt}],
            }
            with httpx.Client(timeout=httpx.Timeout(180.0, connect=15.0)) as client:
                with client.stream("POST", "https://api.anthropic.com/v1/messages", headers=headers, json=payload) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        try:
                            ev = json.loads(raw)
                            if ev.get("type") == "content_block_delta":
                                txt = (ev.get("delta") or {}).get("text")
                                if txt:
                                    yield txt
                        except json.JSONDecodeError:
                            continue
            return

        # OpenAI / OpenRouter / Custom OpenAI-Compatible SSE
        url = _openai_endpoint(provider, base_url)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if provider == "openrouter":
            headers["X-Title"] = "SecureDoc AI"
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
        }
        with httpx.Client(timeout=httpx.Timeout(180.0, connect=15.0)) as client:
            with client.stream("POST", url, headers=headers, json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        break
                    try:
                        ev = json.loads(raw)
                        txt = ((ev.get("choices") or [{}])[0].get("delta") or {}).get("content")
                        if isinstance(txt, str) and txt:
                            yield txt
                    except (json.JSONDecodeError, IndexError, AttributeError):
                        continue
    except Exception as exc:
        logger.warning("BYOK stream failed (%s / %s): %s", provider, model_id, type(exc).__name__)
        raise RuntimeError(_friendly_byok_error(provider, model_id, exc)) from exc
