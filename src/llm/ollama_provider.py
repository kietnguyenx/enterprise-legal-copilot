"""
SecureDoc AI — On-Premise Ollama Provider
Handles local LLM inference (e.g. SecureDoc Qwen 3.5 4B V4 Fast / Deep Thinking)
with native llama.cpp JSON-Schema Grammar-Constrained Decoding & <think> stripping.
"""
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Generator

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
_OLLAMA_CACHE = {"ts": 0.0, "ok": False}
_OLLAMA_TTL_SECONDS = 15.0
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.IGNORECASE | re.DOTALL)


def _get_ollama_base_url() -> str:
    return (os.getenv("OLLAMA_BASE_URL") or OLLAMA_BASE_URL or "http://localhost:11434").rstrip("/")


def _get_ollama_timeout() -> float:
    try:
        return max(15.0, min(600.0, float(os.getenv("OLLAMA_TIMEOUT", "180"))))
    except ValueError:
        return 180.0


def strip_thinking_blocks(text: str) -> str:
    """Loại bỏ thẻ suy luận nội bộ <think>...</think> (kể cả khi Modelfile đã prefill <think>) để giữ JSON/text sạch 100%."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    low = cleaned.lower()
    # Trường hợp Modelfile.thinking đã prefill '<think>\n' trong template nên response chỉ chứa '...reasoning...</think>\nAnswer'
    if "</think>" in low:
        close_idx = low.rfind("</think>")
        after = cleaned[close_idx + len("</think>") :].strip()
        if after:
            cleaned = after
            low = cleaned.lower()
    # Xử lý trường hợp hiếm khi model chạm trần token ngay giữa khối <think> chưa kịp đóng
    if "<think>" in low and "</think>" not in low:
        idx = low.find("<think>")
        before = cleaned[:idx].strip()
        return before if before else cleaned[idx + len("<think>") :].strip()
    return cleaned.strip()


def check_ollama_status(force: bool = False) -> bool:
    """Kiểm tra máy chủ Ollama on-premise có đang chạy hay không"""
    now = time.monotonic()
    if not force and (now - _OLLAMA_CACHE["ts"]) < _OLLAMA_TTL_SECONDS:
        return _OLLAMA_CACHE["ok"]
    try:
        req = urllib.request.Request(f"{_get_ollama_base_url()}/api/tags", headers={"User-Agent": "SecureDoc-AI"})
        with urllib.request.urlopen(req, timeout=0.4) as resp:
            ok = resp.status == 200
    except Exception:
        ok = False
    _OLLAMA_CACHE["ts"] = now
    _OLLAMA_CACHE["ok"] = ok
    return ok


def _resolve_ollama_model(model: str = "") -> str:
    """Cho phép override model local (VD: OLLAMA_MODEL=securedoc-v4-fast hoặc hf.co/...)."""
    clean_model = (model or "").strip()
    if clean_model.lower().startswith("ollama:"):
        clean_model = clean_model[7:].strip()
    env_override = os.getenv("OLLAMA_MODEL", "").strip()
    if env_override and clean_model.lower() in {"", "ollama", "qwen3.5", "qwen3.5:latest", "qwen3.5:local"}:
        return env_override
    return clean_model or "qwen3.5:latest"


def _post_ollama_generate(payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{_get_ollama_base_url()}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _is_thinking_model(model_name: str) -> bool:
    """Nhận diện profile Deep Thinking (VD: securedoc-v4-think, deepseek-r1, qwq)."""
    low = (model_name or "").strip().lower()
    return any(tok in low for tok in ("think", "deepseek-r1", "qwq"))


def call_ollama(
    prompt: str,
    model: str = "qwen3.5:latest",
    json_mode: bool = False,
    response_schema: Any = None,
    strip_thinking: bool = True,
) -> str:
    """Gọi mô hình nội bộ Ollama on-premise (hỗ trợ JSON-Schema GBNF Grammar, native think control & lọc <think>)."""
    clean_model = _resolve_ollama_model(model)
    timeout = _get_ollama_timeout()
    want_think = _is_thinking_model(clean_model) and not json_mode
    payload: dict[str, Any] = {
        "model": clean_model,
        "prompt": prompt,
        "stream": False,
        "think": want_think,
    }
    used_schema_grammar = False
    if json_mode:
        if response_schema is not None and hasattr(response_schema, "model_json_schema"):
            try:
                payload["format"] = response_schema.model_json_schema()
                used_schema_grammar = True
            except Exception:
                payload["format"] = "json"
        else:
            payload["format"] = "json"

    try:
        res = _post_ollama_generate(payload, timeout=timeout)
    except urllib.error.HTTPError as http_err:
        # Fallback an toàn nếu phiên bản Ollama cũ chưa hỗ trợ JSON Schema object hoặc tham số `think`
        if http_err.code == 400 and (used_schema_grammar or "think" in payload):
            fallback_payload = dict(payload)
            if used_schema_grammar:
                fallback_payload["format"] = "json"
            try:
                res = _post_ollama_generate(fallback_payload, timeout=timeout)
            except urllib.error.HTTPError as retry_err:
                if retry_err.code == 400 and "think" in fallback_payload:
                    fallback_payload.pop("think", None)
                    res = _post_ollama_generate(fallback_payload, timeout=timeout)
                else:
                    raise
        else:
            raise

    raw_text = str(res.get("response", ""))
    return strip_thinking_blocks(raw_text) if strip_thinking else raw_text


def stream_ollama(
    prompt: str,
    model: str = "qwen3.5:latest",
    strip_thinking: bool = True,
) -> Generator[str, None, None]:
    """Stream token từ mô hình nội bộ Ollama on-premise (native think control + lọc sạch khối <think>...</think>)."""
    clean_model = _resolve_ollama_model(model)
    want_think = _is_thinking_model(clean_model)
    payload: dict[str, Any] = {
        "model": clean_model,
        "prompt": prompt,
        "stream": True,
        "think": want_think,
    }
    timeout = _get_ollama_timeout()

    def _open_stream(body: dict[str, Any]):
        req = urllib.request.Request(
            f"{_get_ollama_base_url()}/api/generate",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        return urllib.request.urlopen(req, timeout=timeout)

    try:
        resp_ctx = _open_stream(payload)
    except urllib.error.HTTPError as http_err:
        if http_err.code == 400 and "think" in payload:
            fallback_body = dict(payload)
            fallback_body.pop("think", None)
            resp_ctx = _open_stream(fallback_body)
        else:
            raise

    # Khi Modelfile.thinking prefill sẵn `<think>\n`, luồng response bắt đầu ngay bên trong vùng suy luận
    in_think = bool(want_think and strip_thinking)
    pending = ""
    open_tag = "<think>"
    close_tag = "</think>"

    with resp_ctx as resp:
        for line in resp:
            if not line:
                continue
            chunk = json.loads(line.decode("utf-8"))
            # Nếu Ollama tách riêng field `thinking`, thì `response` đã là phần kết luận sạch -> thoát khỏi trạng thái in_think
            if chunk.get("thinking") and in_think:
                in_think = False
            text = chunk.get("response", "")
            if not text:
                continue
            if not strip_thinking:
                yield text
                continue

            pending += text
            while pending:
                low = pending.lower()
                if in_think:
                    end_idx = low.find(close_tag)
                    if end_idx != -1:
                        pending = pending[end_idx + len(close_tag) :].lstrip("\r\n")
                        in_think = False
                        continue
                    # Giữ lại phần đuôi nhỏ phòng trường hợp </think> bị cắt đôi giữa 2 chunk
                    if len(pending) > len(close_tag):
                        pending = pending[-(len(close_tag) - 1) :]
                    break
                else:
                    start_idx = low.find(open_tag)
                    if start_idx != -1:
                        if start_idx > 0:
                            yield pending[:start_idx]
                        pending = pending[start_idx + len(open_tag) :]
                        in_think = True
                        continue
                    # Kiểm tra tiền tố khả dĩ của "<think>" ở cuối chuỗi
                    keep_tail = 0
                    for k in range(min(len(open_tag) - 1, len(pending)), 0, -1):
                        if low.endswith(open_tag[:k]):
                            keep_tail = k
                            break
                    if keep_tail > 0:
                        emit = pending[:-keep_tail]
                        if emit:
                            yield emit
                        pending = pending[-keep_tail:]
                    else:
                        yield pending
                        pending = ""
                    break

        if pending and not in_think:
            yield pending
