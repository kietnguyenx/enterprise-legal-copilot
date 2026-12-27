"""
SecureDoc AI — Global System Configuration & Constants
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"
DATA_DIR = BASE_DIR / "data"
LAWS_DIR = DATA_DIR / "laws"
STORE_PATH = Path(os.getenv("SECURED_STORE_PATH", str(DATA_DIR / "web_sessions.json")))
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
if OPENROUTER_API_KEY.lower().startswith(("your_", "replace_", "changeme")):
    OPENROUTER_API_KEY = ""


def has_openrouter_key() -> bool:
    """Kiểm tra OPENROUTER_API_KEY hợp lệ (đọc bổ sung từ .env mà không ghi đè biến môi trường hiện hành)."""
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        load_dotenv(override=False)
        key = os.getenv("OPENROUTER_API_KEY", "").strip()
    return bool(key) and not key.lower().startswith(("your_", "replace_", "changeme", "dummy"))


def has_cohere_key() -> bool:
    """Kiểm tra COHERE_API_KEY hợp lệ (mở khóa Cohere Command A+ / Command A & Rerank 5/4/3.5)."""
    key = os.getenv("COHERE_API_KEY", "").strip().strip('"').strip("'")
    if not key:
        load_dotenv(override=False)
        key = os.getenv("COHERE_API_KEY", "").strip().strip('"').strip("'")
    return bool(key) and not key.lower().startswith(("your_", "replace_", "changeme", "dummy"))


def has_nvidia_key() -> bool:
    """Kiểm tra NVIDIA_API_KEY hợp lệ (mở khóa NVIDIA NIM: Qwen 4 35B, Kimi K3.1 Pro, GLM 5.3 Flash + Nemotron Guard + GLiNER2-PII)."""
    key = os.getenv("NVIDIA_API_KEY", "").strip().strip('"').strip("'")
    if not key:
        load_dotenv(override=False)
        key = os.getenv("NVIDIA_API_KEY", "").strip().strip('"').strip("'")
    return bool(key) and not key.lower().startswith(("your_", "replace_", "changeme", "dummy"))


def is_production_env() -> bool:
    """Kiểm tra môi trường Production thống nhất cho cả Render (RENDER) và Docker (ENV / ENVIRONMENT)."""
    return bool(
        os.getenv("RENDER")
        or os.getenv("ENV", "").strip().lower() == "production"
        or os.getenv("ENVIRONMENT", "").strip().lower() == "production"
    )
# Backend-only failover models (kept hidden from user-facing model dropdown; Cohere powers RAG Rerank + silent failover)
COHERE_MODELS = [
    {"id": "command-a-plus-05-2026", "label": "Cohere Command A+ (Backend Failover)", "provider": "cohere"},
    {"id": "command-a-03-2025", "label": "Cohere Command A (Backend Failover)", "provider": "cohere"},
]
# Frontier Open-Weight LLMs via NVIDIA NIM (0 MB RAM on Render, ~40 RPM Free Tier, no credit card)
NVIDIA_MODELS = [
    {"id": "qwen/qwen4-35b-a3b", "label": "Qwen 4 35B MoE (NVIDIA NIM)", "provider": "nvidia"},
    {"id": "moonshotai/kimi-k3.1-pro", "label": "Kimi K3.1 Pro (NVIDIA NIM)", "provider": "nvidia"},
    {"id": "z-ai/glm-5.3-flash", "label": "GLM 5.3 Flash (NVIDIA NIM)", "provider": "nvidia"},
]
OPENROUTER_MODELS = [
    {"id": "google/gemma-4-31b-it:free", "label": "Gemma 4 31B (Free)", "provider": "openrouter"},
    {"id": "openrouter/free", "label": "OpenRouter Auto (Free)", "provider": "openrouter"},
]
MODELS = [
    {"id": "gemini-3.5-flash-lite", "label": "✦ Gemini 3.5 Flash Lite (Fast)", "provider": "gemini"},
    {"id": "gemini-3.5-flash", "label": "Gemini 3.5 Flash (Google Cloud)", "provider": "gemini"},
    {"id": "gemini-3.8-flash", "label": "Gemini 3.8 Flash", "provider": "gemini"},
] + NVIDIA_MODELS + OPENROUTER_MODELS + [
    {"id": "ollama:qwen3.5", "label": "✦ Qwen 3.5 (Local On-Prem)", "provider": "ollama"},
]
MODEL_IDS = {m["id"] for m in MODELS}
DEFAULT_MODEL = "gemini-3.5-flash-lite"


def resolve_model(model: str | None) -> str:
    """Xác định model hợp lệ hoặc trả về mặc định"""
    return model if model in MODEL_IDS else DEFAULT_MODEL


def format_human_size(n: int) -> str:
    """Định dạng kích thước file sang KB/MB"""
    return f"{n / 1024 / 1024:.1f} MB" if n > 1024 * 1024 else f"{max(1, n // 1024)} KB"
