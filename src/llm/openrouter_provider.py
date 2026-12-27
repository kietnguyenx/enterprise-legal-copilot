"""OpenRouter provider using an async httpx client with sync router-compatible wrappers."""
import asyncio
import json
import os
import queue
import threading
from typing import Generator, AsyncGenerator
import httpx

API_URL = "https://openrouter.ai/api/v1/chat/completions"


def _headers() -> dict[str, str]:
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        from dotenv import load_dotenv
        load_dotenv(override=False)
        key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key or key.lower().startswith(("your_", "replace_", "changeme")):
        raise RuntimeError("Chưa cấu hình OPENROUTER_API_KEY hợp lệ")
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
            "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "https://securedocai.local"),
            "X-Title": os.getenv("OPENROUTER_APP_NAME", "SecureDoc AI")}


def _run(coro):
    """Run async provider code even when invoked from FastAPI's already-running event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    result, error = [], []
    def worker():
        try: result.append(asyncio.run(coro))
        except BaseException as exc: error.append(exc)
    thread = threading.Thread(target=worker, daemon=True); thread.start(); thread.join()
    if error: raise error[0]
    return result[0]


async def acall_openrouter(prompt: str, model: str, json_mode: bool = False) -> str:
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=15.0)) as client:
        response = await client.post(API_URL, headers=_headers(), json=payload)
        if response.status_code == 400 and json_mode:
            # Some OpenRouter free endpoints (e.g., Gemma 4 Free) reject response_format=json_object
            payload.pop("response_format", None)
            response = await client.post(API_URL, headers=_headers(), json=payload)
        response.raise_for_status()
        data = response.json()
    return data["choices"][0]["message"].get("content") or ""


def call_openrouter(prompt: str, model: str, json_mode: bool = False) -> str:
    return _run(acall_openrouter(prompt, model, json_mode))


async def astream_openrouter(prompt: str, model: str) -> AsyncGenerator[str, None]:
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True}
    async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=15.0)) as client:
        async with client.stream("POST", API_URL, headers=_headers(), json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line or not line.startswith("data:"): continue
                raw = line[5:].strip()
                if raw == "[DONE]": break
                try:
                    data = json.loads(raw)
                    text = data.get("choices", [{}])[0].get("delta", {}).get("content")
                    if isinstance(text, str) and text: yield text
                except (json.JSONDecodeError, IndexError, AttributeError):
                    continue


def stream_openrouter(prompt: str, model: str) -> Generator[str, None, None]:
    """Expose async SSE as the synchronous generator expected by current analyzer/router."""
    items: queue.Queue = queue.Queue()
    sentinel = object()
    async def consume():
        async for piece in astream_openrouter(prompt, model): items.put(("data", piece))
    def worker():
        try: asyncio.run(consume())
        except BaseException as exc: items.put(("error", exc))
        finally: items.put(("done", sentinel))
    threading.Thread(target=worker, daemon=True).start()
    while True:
        kind, value = items.get()
        if kind == "data": yield value
        elif kind == "error": raise value
        else: break
