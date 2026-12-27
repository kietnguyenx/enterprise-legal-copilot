"""
SecureDoc AI — Google Gemini Cloud Provider
Handles interactions with Google Gemini Flash 3.5 / 3.8 models via official google-genai SDK.
"""
import os
import logging
from typing import Generator
from google import genai
from google.genai import types

FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"]
_CLIENT_CACHE: dict[str, genai.Client] = {}


def get_gemini_client() -> genai.Client:
    """Khởi tạo hoặc tái sử dụng Gemini API Client (giữ HTTP keep-alive pool tránh tốn TLS handshake mỗi lượt)"""
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    cached = _CLIENT_CACHE.get(api_key)
    if cached is not None:
        return cached
    client = genai.Client(api_key=api_key or None)
    _CLIENT_CACHE[api_key] = client
    return client


def _preferred_thinking_config(model_candidate: str) -> types.ThinkingConfig | None:
    """
    Chọn cấu hình Thinking chuẩn theo từng thế hệ model Gemini để tối ưu độ trễ TTFT:
    - Gemini 3.5 Flash Lite / 3.1 Flash Lite / 3.6 Flash / 3.5 Flash: thinking_level='minimal' (~0.7-1.5s TTFT)
    - Gemini 4 (Hydrogen/Argon/Neon/Carbon) & Gemini 3.8/3.7/Pro 3.x: thinking_level='low'
    - Gemini 2.5 legacy: thinking_budget=0
    """
    m = (model_candidate or "").strip().lower()
    if any(tok in m for tok in ("gemini-4", "3.8-flash", "3.7-flash", "3.1-pro", "3-pro")):
        return types.ThinkingConfig(thinking_level="low")
    if any(tok in m for tok in ("3.5-flash", "3.6-flash", "3.1-flash", "3-flash")):
        return types.ThinkingConfig(thinking_level="minimal")
    if "2.5" in m:
        return types.ThinkingConfig(thinking_budget=0)
    return types.ThinkingConfig(thinking_level="minimal")


def _build_gen_config(
    model_candidate: str = "gemini-3.5-flash-lite",
    json_mode: bool = False,
    response_schema=None,
) -> types.GenerateContentConfig:
    kwargs: dict = {}
    t_cfg = _preferred_thinking_config(model_candidate)
    if t_cfg is not None:
        kwargs["thinking_config"] = t_cfg
    if json_mode:
        kwargs["response_mime_type"] = "application/json"
        if response_schema is not None:
            kwargs["response_schema"] = response_schema
    return types.GenerateContentConfig(**kwargs)


def _is_thinking_config_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("thinking", "schema", "invalid_argument", "400"))


def call_gemini(
    prompt: str,
    model_candidate: str = "gemini-3.5-flash-lite",
    json_mode: bool = False,
    response_schema=None,
) -> str:
    """Gọi Gemini Cloud API đơn lẻ với thinking_level tối ưu tốc độ & Pydantic v2 Structured Outputs."""
    client = get_gemini_client()
    try:
        response = client.models.generate_content(
            model=model_candidate,
            contents=prompt,
            config=_build_gen_config(
                model_candidate=model_candidate,
                json_mode=json_mode,
                response_schema=response_schema,
            ),
        )
    except Exception as exc:
        if _is_thinking_config_error(exc):
            fallback_cfg = types.GenerateContentConfig(response_mime_type="application/json") if json_mode else None
            response = client.models.generate_content(model=model_candidate, contents=prompt, config=fallback_cfg)
        else:
            raise
    return response.text


def stream_gemini(prompt: str, model_candidate: str = "gemini-3.5-flash-lite") -> Generator[str, None, None]:
    """Stream token từ Gemini Cloud API với thinking_level tối ưu tốc độ TTFT."""
    client = get_gemini_client()
    try:
        stream = client.models.generate_content_stream(
            model=model_candidate,
            contents=prompt,
            config=_build_gen_config(model_candidate=model_candidate, json_mode=False),
        )
        for chunk in stream:
            if getattr(chunk, "text", None):
                yield chunk.text
    except Exception as exc:
        if not _is_thinking_config_error(exc):
            raise
        stream = client.models.generate_content_stream(model=model_candidate, contents=prompt)
        for chunk in stream:
            if getattr(chunk, "text", None):
                yield chunk.text
