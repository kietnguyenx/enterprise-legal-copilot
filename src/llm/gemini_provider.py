"""
SecureDoc AI — Google Gemini Cloud Provider
Handles interactions with Google Gemini Flash 3.5 / 3.8 models via official google-genai SDK.
"""
import os
import logging
from typing import Generator
from google import genai
from google.genai import types

FALLBACK_MODELS = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash"]


def get_gemini_client() -> genai.Client:
    """Khởi tạo Gemini API Client"""
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def _build_gen_config(json_mode: bool = False, thinking_budget: int = 0) -> types.GenerateContentConfig:
    kwargs: dict = {"thinking_config": types.ThinkingConfig(thinking_budget=thinking_budget)}
    if json_mode:
        kwargs["response_mime_type"] = "application/json"
    return types.GenerateContentConfig(**kwargs)


def call_gemini(prompt: str, model_candidate: str = "gemini-3.5-flash", json_mode: bool = False) -> str:
    """Gọi Gemini Cloud API đơn lẻ (giới hạn thinking_budget hợp lý để phản hồi nhanh và tiết kiệm quota)"""
    client = get_gemini_client()
    budget = 512 if json_mode else 0
    try:
        response = client.models.generate_content(
            model=model_candidate,
            contents=prompt,
            config=_build_gen_config(json_mode=json_mode, thinking_budget=budget),
        )
    except Exception as exc:
        if "thinking" in str(exc).lower():
            fallback_cfg = types.GenerateContentConfig(response_mime_type="application/json") if json_mode else None
            response = client.models.generate_content(model=model_candidate, contents=prompt, config=fallback_cfg)
        else:
            raise
    return response.text


def stream_gemini(prompt: str, model_candidate: str = "gemini-3.5-flash") -> Generator[str, None, None]:
    """Stream token từ Gemini Cloud API (tắt thinking ngầm dài để giảm TTFT từ ~28s xuống ~2-4s)"""
    client = get_gemini_client()
    try:
        stream = client.models.generate_content_stream(
            model=model_candidate,
            contents=prompt,
            config=_build_gen_config(json_mode=False, thinking_budget=0),
        )
        for chunk in stream:
            if getattr(chunk, "text", None):
                yield chunk.text
    except Exception as exc:
        if "thinking" not in str(exc).lower():
            raise
        stream = client.models.generate_content_stream(model=model_candidate, contents=prompt)
        for chunk in stream:
            if getattr(chunk, "text", None):
                yield chunk.text
