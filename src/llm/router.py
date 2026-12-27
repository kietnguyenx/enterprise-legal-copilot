"""
SecureDoc AI — Enterprise Hybrid LLM Router
Orchestrates intelligent model dispatching, cloud vs on-premise routing, and automatic failover.
"""
import logging
import os
import time
from typing import Any, Generator
from src.llm.byok_provider import call_byok, stream_byok
from src.llm.cohere_provider import call_cohere, stream_cohere
from src.llm.gemini_provider import call_gemini, stream_gemini, FALLBACK_MODELS
from src.llm.nvidia_provider import call_nvidia, stream_nvidia
from src.llm.ollama_provider import call_ollama, stream_ollama, check_ollama_status
from src.llm.openrouter_provider import call_openrouter, stream_openrouter
from src.config import (
    COHERE_MODELS,
    NVIDIA_MODELS,
    OPENROUTER_MODELS,
    has_cohere_key,
    has_nvidia_key,
    has_openrouter_key,
    is_production_env,
)

_COHERE_MODEL_IDS = [item["id"] for item in COHERE_MODELS]
_NVIDIA_MODEL_IDS = [item["id"] for item in NVIDIA_MODELS]
_OPENROUTER_MODEL_IDS = [item["id"] for item in OPENROUTER_MODELS]
_OVERLOAD_TOKENS = ("503", "unavailable", "high demand", "overloaded", "429", "resource_exhausted", "rate limit")


def _is_ollama_model(model_name: str) -> bool:
    """Phân biệt rõ Ollama On-Premise với Qwen/Kimi/GLM chạy trên NVIDIA NIM cloud."""
    low = (model_name or "").strip().lower()
    if low in _NVIDIA_MODEL_IDS or "/" in low:
        return False
    return low.startswith("ollama") or low in {"qwen3.5", "qwen3.5:latest", "qwen3.5:local", "qwen2.5:latest"}


def _nvidia_fallback_order(exclude: str | None = None) -> list[str]:
    """Ưu tiên Qwen 4 35B MoE (nhanh nhất) -> GLM 5.3 Flash -> Kimi K3.1 Pro."""
    priority = {
        "qwen/qwen4-35b-a3b": 0,
        "z-ai/glm-5.3-flash": 1,
        "moonshotai/kimi-k3.1-pro": 2,
    }
    ordered = sorted(_NVIDIA_MODEL_IDS, key=lambda m: priority.get(m, 9))
    return [m for m in ordered if m != exclude]


def _transient_retry_delay() -> float:
    try:
        return max(0.0, min(5.0, float(os.getenv("LLM_TRANSIENT_RETRY_DELAY", "0.9"))))
    except ValueError:
        return 0.9


def _is_transient_overload(err: Exception) -> bool:
    msg = str(err).lower()
    return any(tok in msg for tok in ("503", "unavailable", "high demand", "overloaded"))


class AllProvidersUnavailableError(RuntimeError):
    """Raised when every configured LLM provider in the failover chain fails."""


def _openrouter_fallback_order(exclude: str | None = None) -> list[str]:
    """Ưu tiên openrouter/free (auto-router ổn định nhất) rồi tới các model OpenRouter còn lại."""
    ordered = sorted(_OPENROUTER_MODEL_IDS, key=lambda m: 0 if m == "openrouter/free" else 1)
    return [m for m in ordered if m != exclude]


def _can_try_ollama() -> bool:
    """Chỉ fallback sang Ollama nội bộ khi không ở môi trường cloud (hoặc có OLLAMA_BASE_URL từ xa) và dịch vụ đang online."""
    custom_url = os.getenv("OLLAMA_BASE_URL", "").strip()
    if is_production_env() and (not custom_url or "localhost" in custom_url or "127.0.0.1" in custom_url):
        return False
    return check_ollama_status()


def _format_user_friendly_error(errors: list[str]) -> str:
    """Ẩn traceback/JSON kỹ thuật thô (Errno 111, dict 503) khỏi UI người dùng, vẫn giữ log chi tiết phía server."""
    joined = " | ".join(errors).lower()
    if any(tok in joined for tok in _OVERLOAD_TOKENS):
        return (
            "Máy chủ AI hiện đang quá tải tạm thời do lưu lượng truy cập cao. "
            "Hệ thống đã tự động thử các mô hình dự phòng nhưng tất cả đều đang bận — "
            "vui lòng thử lại sau 10–30 giây hoặc chuyển sang mô hình khác ở góc trên bên phải."
        )
    return (
        "Không thể kết nối tới dịch vụ AI vào lúc này. "
        "Vui lòng thử lại sau giây lát hoặc chuyển sang mô hình khác ở góc trên bên phải."
    )


def call_with_fallback(
    prompt: str,
    primary_model: str = "gemini-3.5-flash-lite",
    json_mode: bool = False,
    byok: dict[str, Any] | None = None,
    response_schema: Any = None,
) -> str:
    """Hybrid Router: Tự động chuyển đổi giữa BYOK cá nhân hoặc Gemini Cloud ↔ OpenRouter Cloud ↔ Ollama On-Premise."""
    if byok and byok.get("api_key"):
        return call_byok(prompt, byok=byok, json_mode=json_mode)

    errors: list[str] = []
    tried_cohere: set[str] = set()
    tried_nvidia: set[str] = set()
    tried_openrouter: set[str] = set()
    tried_ollama = False

    # 0. Nếu chọn Cohere Command A+ / Command A làm model chính
    if primary_model in _COHERE_MODEL_IDS or primary_model.lower().startswith("command-"):
        tried_cohere.add(primary_model)
        try:
            return call_cohere(prompt, model=primary_model, json_mode=json_mode)
        except Exception as e:
            errors.append(f"cohere:{primary_model}={e}")
            logging.warning("Cohere model %s lỗi (%s), fallback sang Gemini Cloud", primary_model, e)
            primary_model = "gemini-3.5-flash-lite"

    # 0b. Nếu chọn NVIDIA NIM Open-Weight (Qwen 4 35B / Kimi K3.1 Pro / GLM 5.3 Flash) làm model chính
    if primary_model in _NVIDIA_MODEL_IDS:
        tried_nvidia.add(primary_model)
        try:
            return call_nvidia(prompt, model=primary_model, json_mode=json_mode)
        except Exception as e:
            errors.append(f"nvidia:{primary_model}={e}")
            logging.warning("NVIDIA NIM model %s lỗi (%s), fallback sang Gemini Cloud", primary_model, e)
            primary_model = "gemini-3.5-flash-lite"

    # 1. Nếu chọn OpenRouter làm model chính
    if primary_model in _OPENROUTER_MODEL_IDS:
        tried_openrouter.add(primary_model)
        try:
            return call_openrouter(prompt, model=primary_model, json_mode=json_mode)
        except Exception as e:
            errors.append(f"openrouter:{primary_model}={e}")
            logging.warning("OpenRouter model %s lỗi (%s), fallback sang Gemini Cloud", primary_model, e)
            primary_model = "gemini-3.5-flash-lite"

    # 2. Nếu chọn mô hình On-Premise Ollama làm model chính
    if _is_ollama_model(primary_model):
        tried_ollama = True
        try:
            return call_ollama(prompt, model=primary_model, json_mode=json_mode)
        except Exception as e:
            errors.append(f"ollama:{primary_model}={e}")
            logging.warning("Ollama local model (%s) không phản hồi (%s), tự động chuyển sang Cloud Gemini...", primary_model, e)
            primary_model = "gemini-3.5-flash-lite"

    # 3. Chuỗi Gemini Cloud (tự động retry nhanh 1 nhịp khi model chính gặp nghẽn 503 tức thời)
    models_to_try = [primary_model] + [m for m in FALLBACK_MODELS if m != primary_model]
    retry_delay = _transient_retry_delay()
    for idx, model_candidate in enumerate(models_to_try):
        attempts = 2 if idx == 0 else 1
        for attempt in range(attempts):
            try:
                if response_schema is not None:
                    try:
                        return call_gemini(
                            prompt,
                            model_candidate=model_candidate,
                            json_mode=json_mode,
                            response_schema=response_schema,
                        )
                    except TypeError:
                        return call_gemini(prompt, model_candidate=model_candidate, json_mode=json_mode)
                return call_gemini(prompt, model_candidate=model_candidate, json_mode=json_mode)
            except Exception as e:
                if attempt == 0 and attempts > 1 and _is_transient_overload(e):
                    logging.warning("Model %s tạm nghẽn 503, tự động thử lại sau %.1fs...", model_candidate, retry_delay)
                    if retry_delay > 0:
                        time.sleep(retry_delay)
                    continue
                errors.append(f"gemini:{model_candidate}={e}")
                logging.warning("Model %s gặp lỗi (%s), đang chuyển sang model dự phòng...", model_candidate, e)
                break

    # 3b. Cross-provider Cloud Failover -> NVIDIA NIM Open-Weight (40 RPM free, khi có NVIDIA_API_KEY)
    if has_nvidia_key():
        for nv_model in _nvidia_fallback_order():
            if nv_model in tried_nvidia:
                continue
            tried_nvidia.add(nv_model)
            try:
                logging.warning("Gemini fallback exhausted; switching to NVIDIA NIM model %s", nv_model)
                return call_nvidia(prompt, model=nv_model, json_mode=json_mode)
            except Exception as nv_err:
                errors.append(f"nvidia:{nv_model}={nv_err}")
                logging.warning("NVIDIA NIM fallback %s gặp lỗi (%s)", nv_model, nv_err)

    # 4. Cross-provider Cloud Failover -> OpenRouter (khi Gemini bị 503/429 mà đã cấu hình OPENROUTER_API_KEY)
    if has_openrouter_key():
        for or_model in _openrouter_fallback_order():
            if or_model in tried_openrouter:
                continue
            tried_openrouter.add(or_model)
            try:
                logging.warning("Gemini fallback exhausted; switching to OpenRouter cloud model %s", or_model)
                return call_openrouter(prompt, model=or_model, json_mode=json_mode)
            except Exception as or_err:
                errors.append(f"openrouter:{or_model}={or_err}")
                logging.warning("OpenRouter fallback %s gặp lỗi (%s)", or_model, or_err)

    # 4b. Cross-provider Cloud Failover -> Cohere Command A (nếu đã cấu hình COHERE_API_KEY)
    if has_cohere_key() and not tried_cohere:
        try:
            logging.warning("Gemini/OpenRouter exhausted; switching to Cohere Command A")
            return call_cohere(prompt, model="command-a-plus-05-2026", json_mode=json_mode)
        except Exception as coh_err:
            errors.append(f"cohere:fallback={coh_err}")
            logging.warning("Cohere fallback gặp lỗi (%s)", coh_err)

    # 5. Chốt chặn cuối: Ollama On-Premise (chỉ gọi khi thực sự khả dụng, tránh Errno 111 trên Render)
    if not tried_ollama and _can_try_ollama():
        try:
            logging.warning("Cloud providers exhausted; trying local Ollama model")
            return call_ollama(prompt, model="qwen3.5:latest", json_mode=json_mode)
        except Exception as local_err:
            errors.append(f"ollama:qwen3.5={local_err}")

    logging.error("All LLM failover candidates failed: %s", " ; ".join(errors))
    raise AllProvidersUnavailableError(_format_user_friendly_error(errors))


def stream_with_fallback(
    prompt: str,
    primary_model: str = "gemini-3.5-flash-lite",
    byok: dict[str, Any] | None = None,
) -> Generator[str, None, None]:
    """Hybrid Router Streaming: Stream token mượt từ BYOK cá nhân hoặc tự động failover Gemini ↔ OpenRouter ↔ Ollama."""
    if byok and byok.get("api_key"):
        yield from stream_byok(prompt, byok=byok)
        return

    errors: list[str] = []
    tried_cohere: set[str] = set()
    tried_nvidia: set[str] = set()
    tried_openrouter: set[str] = set()
    tried_ollama = False

    # 0. Nếu chọn Cohere Command A+ / Command A làm model chính
    if primary_model in _COHERE_MODEL_IDS or primary_model.lower().startswith("command-"):
        tried_cohere.add(primary_model)
        emitted = False
        try:
            for chunk in stream_cohere(prompt, model=primary_model):
                emitted = True
                yield chunk
            return
        except Exception as e:
            errors.append(f"cohere:{primary_model}={e}")
            logging.warning("Cohere stream %s lỗi (%s), fallback sang Gemini Cloud", primary_model, e)
            if emitted:
                return
            primary_model = "gemini-3.5-flash-lite"

    # 0b. Nếu chọn NVIDIA NIM Open-Weight làm model chính
    if primary_model in _NVIDIA_MODEL_IDS:
        tried_nvidia.add(primary_model)
        emitted = False
        try:
            for chunk in stream_nvidia(prompt, model=primary_model):
                emitted = True
                yield chunk
            return
        except Exception as e:
            errors.append(f"nvidia:{primary_model}={e}")
            logging.warning("NVIDIA NIM stream %s lỗi (%s), fallback sang Gemini Cloud", primary_model, e)
            if emitted:
                return
            primary_model = "gemini-3.5-flash-lite"

    # 1. Nếu chọn OpenRouter làm model chính
    if primary_model in _OPENROUTER_MODEL_IDS:
        tried_openrouter.add(primary_model)
        emitted = False
        try:
            for chunk in stream_openrouter(prompt, model=primary_model):
                emitted = True
                yield chunk
            return
        except Exception as e:
            errors.append(f"openrouter:{primary_model}={e}")
            logging.warning("OpenRouter stream %s lỗi (%s), fallback sang Gemini Cloud", primary_model, e)
            if emitted:
                return
            primary_model = "gemini-3.5-flash-lite"

    # 2. Nếu chọn Ollama On-Premise làm model chính
    if _is_ollama_model(primary_model):
        tried_ollama = True
        emitted = False
        try:
            for chunk in stream_ollama(prompt, model=primary_model):
                emitted = True
                yield chunk
            return
        except Exception as e:
            errors.append(f"ollama:{primary_model}={e}")
            logging.warning("Ollama stream (%s) gặp lỗi (%s), tự động chuyển về Cloud Gemini...", primary_model, e)
            if emitted:
                return
            primary_model = "gemini-3.5-flash-lite"

    # 3. Chuỗi Gemini Cloud (tự động retry nhanh 1 nhịp khi model chính gặp nghẽn 503 trước khi xuất token)
    models_to_try = [primary_model] + [m for m in FALLBACK_MODELS if m != primary_model]
    retry_delay = _transient_retry_delay()
    for idx, model_candidate in enumerate(models_to_try):
        attempts = 2 if idx == 0 else 1
        for attempt in range(attempts):
            emitted = False
            try:
                for chunk in stream_gemini(prompt, model_candidate=model_candidate):
                    emitted = True
                    yield chunk
                return
            except Exception as e:
                if emitted:
                    errors.append(f"gemini:{model_candidate}={e}")
                    return
                if attempt == 0 and attempts > 1 and _is_transient_overload(e):
                    logging.warning("Stream model %s tạm nghẽn 503, tự động thử lại sau %.1fs...", model_candidate, retry_delay)
                    if retry_delay > 0:
                        time.sleep(retry_delay)
                    continue
                errors.append(f"gemini:{model_candidate}={e}")
                logging.warning("Stream model %s gặp lỗi (%s), đang chuyển sang model dự phòng...", model_candidate, e)
                break

    # 3b. Cross-provider Cloud Failover -> NVIDIA NIM Open-Weight
    if has_nvidia_key():
        for nv_model in _nvidia_fallback_order():
            if nv_model in tried_nvidia:
                continue
            tried_nvidia.add(nv_model)
            emitted = False
            try:
                logging.warning("Gemini stream fallback exhausted; switching to NVIDIA NIM model %s", nv_model)
                for chunk in stream_nvidia(prompt, model=nv_model):
                    emitted = True
                    yield chunk
                return
            except Exception as nv_err:
                errors.append(f"nvidia:{nv_model}={nv_err}")
                logging.warning("NVIDIA NIM stream fallback %s gặp lỗi (%s)", nv_model, nv_err)
                if emitted:
                    return

    # 4. Cross-provider Cloud Failover -> OpenRouter
    if has_openrouter_key():
        for or_model in _openrouter_fallback_order():
            if or_model in tried_openrouter:
                continue
            tried_openrouter.add(or_model)
            emitted = False
            try:
                logging.warning("Gemini stream fallback exhausted; switching to OpenRouter cloud model %s", or_model)
                for chunk in stream_openrouter(prompt, model=or_model):
                    emitted = True
                    yield chunk
                return
            except Exception as or_err:
                errors.append(f"openrouter:{or_model}={or_err}")
                logging.warning("OpenRouter stream fallback %s gặp lỗi (%s)", or_model, or_err)
                if emitted:
                    return

    # 4b. Cross-provider Cloud Failover -> Cohere Command A
    if has_cohere_key() and not tried_cohere:
        emitted = False
        try:
            logging.warning("Gemini/OpenRouter stream exhausted; switching to Cohere Command A")
            for chunk in stream_cohere(prompt, model="command-a-plus-05-2026"):
                emitted = True
                yield chunk
            return
        except Exception as coh_err:
            errors.append(f"cohere:stream_fallback={coh_err}")
            logging.warning("Cohere stream fallback gặp lỗi (%s)", coh_err)
            if emitted:
                return

    # 5. Chốt chặn cuối: Ollama On-Premise (chỉ gọi khi thực sự đang chạy cục bộ)
    if not tried_ollama and _can_try_ollama():
        try:
            logging.warning("Cloud stream providers exhausted; trying local Ollama model")
            yield from stream_ollama(prompt, model="qwen3.5:latest")
            return
        except Exception as local_err:
            errors.append(f"ollama:qwen3.5={local_err}")

    logging.error("All streaming LLM failover candidates failed: %s", " ; ".join(errors))
    raise AllProvidersUnavailableError(_format_user_friendly_error(errors))
