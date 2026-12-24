# src/crypto_vault.py — AES/Fernet Encryption Vault for User BYOK API Keys
"""
Kho mã hóa đối xứng (Fernet = AES-128-CBC + HMAC-SHA256) dùng thư viện `cryptography`:
- Mã hóa API Key BYOK của từng người dùng trước khi lưu xuống Supabase PostgreSQL / SQLite.
- Tuyệt đối không lưu plaintext API key trong Database hoặc log.
- Tự động nhận diện nhà cung cấp từ tiền tố API Key (OpenAI, Anthropic, Google Gemini, OpenRouter, Custom).
"""
from __future__ import annotations

import base64
import hashlib
import os
from functools import lru_cache
from cryptography.fernet import Fernet, InvalidToken


PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o",
    "anthropic": "claude-sonnet-4-20250514",
    "gemini": "gemini-2.5-pro",
    "openrouter": "anthropic/claude-sonnet-4",
    "custom": "deepseek-chat",
}


def detect_provider_from_key(api_key: str, base_url: str = "") -> str:
    """Tự động nhận diện hãng AI từ tiền tố API key (không cần dropdown chọn nhà cung cấp)."""
    k = (api_key or "").strip()
    url = (base_url or "").strip()
    if url:
        return "custom"
    if k.startswith("sk-ant-"):
        return "anthropic"
    if k.startswith("sk-or-"):
        return "openrouter"
    if k.startswith("AIza"):
        return "gemini"
    if k.startswith("sk-"):
        return "openai"
    return "custom"


def mask_api_key(api_key: str) -> str:
    """Tạo chuỗi che an toàn để hiển thị trên UI (không bao giờ trả key gốc về frontend)."""
    k = (api_key or "").strip()
    if len(k) <= 10:
        return "••••••••"
    prefix_len = 7 if k.startswith(("sk-ant-", "sk-proj", "sk-or-")) else 5
    return f"{k[:prefix_len]}••••{k[-4:]}"


def _derive_fernet_key() -> bytes:
    """Sinh khóa Fernet 32-byte chuẩn Base64URL ổn định từ biến môi trường bí mật."""
    raw = (
        os.getenv("WORKSPACE_SECRET_KEY", "").strip()
        or os.getenv("SUPABASE_JWT_SECRET", "").strip()
        or os.getenv("DATABASE_URL", "").strip()
        or "securedoc-ai-local-vault-seed-v1"
    )
    digest = hashlib.sha256(f"securedoc-vault::{raw}".encode("utf-8")).digest()
    return base64.urlsafe_b64encode(digest)


def _get_fernet() -> Fernet:
    return Fernet(_derive_fernet_key())


def encrypt_secret(plaintext: str) -> str:
    """Mã hóa chuỗi bí mật thành token Fernet ASCII an toàn để lưu DB."""
    clean = (plaintext or "").strip()
    if not clean:
        raise ValueError("API key không được để trống")
    return _get_fernet().encrypt(clean.encode("utf-8")).decode("ascii")


def decrypt_secret(ciphertext: str) -> str:
    """Giải mã token Fernet trong RAM ngay lúc gọi API (không ghi đĩa/log)."""
    try:
        return _get_fernet().decrypt((ciphertext or "").encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError) as exc:
        raise ValueError("Không thể giải mã API key đã lưu (khóa mã hóa máy chủ có thể đã thay đổi). Vui lòng thêm lại key.") from exc
