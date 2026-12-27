"""Cohere v2 Chat API provider (Command A+ & Command A) with persistent HTTP keep-alive & SSE streaming."""
from __future__ import annotations

import json
import logging
import os
import threading
from typing import Generator

import httpx

COHERE_CHAT_URL = "https://api.cohere.com/v2/chat"
_COHERE_FALLBACK_ORDER = ("command-a-plus-05-2026", "command-a-03-2025")

_CLIENT_LOCK = threading.Lock()
_SYNC_CLIENT: httpx.Client | None = None
_UNSUPPORTED_MODELS: set[str] = set()


def _get_cohere_api_key() -> str:
    key = os.getenv("COHERE_API_KEY", "").strip().strip('"').strip("'")
    if not key:
        from dotenv import load_dotenv
        load_dotenv(override=False)
        key = os.getenv("COHERE_API_KEY", "").strip().strip('"').strip("'")
    if not key or key.lower().startswith(("your_", "replace_", "changeme", "dummy")):
        raise RuntimeError("Chưa cấu hình COHERE_API_KEY hợp lệ")
    return key


def _get_sync_client(transport=None) -> httpx.Client:
    if transport is not None:
        return httpx.Client(timeout=httpx.Timeout(90.0, connect=12.0), follow_redirects=False, transport=transport)
    global _SYNC_CLIENT
    with _CLIENT_LOCK:
        if _SYNC_CLIENT is None or _SYNC_CLIENT.is_closed:
            _SYNC_CLIENT = httpx.Client(timeout=httpx.Timeout(90.0, connect=12.0), follow_redirects=False)
        return _SYNC_CLIENT


def _candidate_models(requested: str) -> list[str]:
    req = (requested or "command-a-03-2025").strip()
    chain = [req] + [m for m in _COHERE_FALLBACK_ORDER if m != req]
    filtered = [m for m in chain if m not in _UNSUPPORTED_MODELS]
    return filtered or [req]


def _extract_chat_text(data: dict) -> str:
    msg = data.get("message") if isinstance(data, dict) else None
    if isinstance(msg, dict):
        content = msg.get("content")
        if isinstance(content, list):
            parts = [
                str(item.get("text"))
                for item in content
                if isinstance(item, dict) and item.get("text")
            ]
            if parts:
                return "".join(parts)
        elif isinstance(content, str):
            return content
    if isinstance(data, dict) and isinstance(data.get("text"), str):
        return data["text"]
    return ""


def call_cohere(prompt: str, model: str = "command-a-plus-05-2026", json_mode: bool = False, transport=None) -> str:
    """Call Cohere v2 Chat API synchronously with automatic model fallback (Command A+ -> Command A)."""
    api_key = _get_cohere_api_key()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    client = _get_sync_client(transport=transport)
    own_client = transport is not None
    last_err: Exception | None = None

    try:
        for candidate in _candidate_models(model):
            payload: dict = {
                "model": candidate,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            try:
                resp = client.post(COHERE_CHAT_URL, headers=headers, json=payload)
                if resp.status_code == 400 and json_mode:
                    payload.pop("response_format", None)
                    resp = client.post(COHERE_CHAT_URL, headers=headers, json=payload)
                if resp.status_code in (404, 400):
                    body_low = resp.text.lower()
                    if any(tok in body_low for tok in ("model", "not found", "unsupported", "invalid")):
                        _UNSUPPORTED_MODELS.add(candidate)
                        logging.warning("Cohere model '%s' chưa khả dụng trên key này, tự chuyển sang bản kế tiếp.", candidate)
                        last_err = httpx.HTTPStatusError(
                            f"Cohere model unavailable: {candidate}", request=resp.request, response=resp
                        )
                        continue
                resp.raise_for_status()
                text = _extract_chat_text(resp.json())
                if text:
                    return text
                raise RuntimeError(f"Cohere '{candidate}' trả về phản hồi rỗng.")
            except Exception as exc:
                last_err = exc
                if candidate in _UNSUPPORTED_MODELS:
                    continue
                raise
    finally:
        if own_client:
            client.close()

    raise last_err or RuntimeError("Không thể gọi Cohere Chat API.")


def stream_cohere(prompt: str, model: str = "command-a-plus-05-2026", transport=None) -> Generator[str, None, None]:
    """Stream tokens from Cohere v2 Chat API (SSE) with automatic Command A+ -> Command A fallback."""
    api_key = _get_cohere_api_key()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    client = _get_sync_client(transport=transport)
    own_client = transport is not None
    last_err: Exception | None = None

    try:
        for candidate in _candidate_models(model):
            payload = {
                "model": candidate,
                "messages": [{"role": "user", "content": prompt}],
                "stream": True,
            }
            emitted = False
            try:
                with client.stream("POST", COHERE_CHAT_URL, headers=headers, json=payload) as resp:
                    if resp.status_code in (404, 400):
                        raw_body = resp.read().decode("utf-8", errors="ignore").lower()
                        if any(tok in raw_body for tok in ("model", "not found", "unsupported", "invalid")):
                            _UNSUPPORTED_MODELS.add(candidate)
                            logging.warning("Cohere stream model '%s' chưa khả dụng, tự chuyển sang bản kế tiếp.", candidate)
                            last_err = httpx.HTTPStatusError(
                                f"Cohere model unavailable: {candidate}", request=resp.request, response=resp
                            )
                            continue
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if not raw or raw == "[DONE]":
                            break
                        try:
                            evt = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        evt_type = evt.get("type", "")
                        if evt_type == "content-delta":
                            delta = evt.get("delta") or {}
                            msg = delta.get("message") or {}
                            content = msg.get("content") or {}
                            piece = content.get("text") if isinstance(content, dict) else (content if isinstance(content, str) else "")
                            if piece:
                                emitted = True
                                yield piece
                        elif evt_type == "message-end":
                            break
                if emitted:
                    return
            except Exception as exc:
                last_err = exc
                if emitted:
                    return
                if candidate in _UNSUPPORTED_MODELS:
                    continue
                raise
    finally:
        if own_client:
            client.close()

    if last_err is not None:
        raise last_err
