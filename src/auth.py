# src/auth.py — Supabase JWT Authentication & User Isolation Dependency
"""
Xác thực người dùng qua Supabase JWT (Bearer Token) và phân tách dữ liệu (User Isolation):
- Nếu có SUPABASE_JWT_SECRET trong .env: Xác minh chữ ký HS256 & thời hạn token (exp).
- Nếu chưa cấu hình secret (môi trường local dev): Giải mã an toàn JWT payload hoặc dùng header X-User-Email.
- Nếu là khách / test tự động chưa gửi token: Trả về Guest User để đảm bảo tương thích ngược.
"""

import os
import re
import json
import time
import hmac
import base64
import hashlib
import logging
import urllib.request
from dataclasses import dataclass
from typing import Optional
from urllib.parse import unquote
from fastapi import Depends, Request, HTTPException

logger = logging.getLogger("securedoc.auth")

DEFAULT_SUPABASE_URL = "https://iodflivbxuklkupfphsu.supabase.co"
_JWKS_CACHE: dict[str, object] = {"fetched_at": 0.0, "keys": {}}
_JWKS_TTL_SECONDS = 3600.0


def _get_admin_emails() -> set[str]:
    raw = os.getenv(
        "ADMIN_EMAILS",
        "nguyendaoanhkiet2606@gmail.com,khoa.nguyen@securedoc.ai,admin@securedoc.ai",
    )
    return {e.strip().lower() for e in raw.split(",") if e.strip()}


@dataclass
class AuthUser:
    id: str
    email: str
    name: str
    role: str = "lawyer"  # "admin", "lawyer", "auditor", "viewer"
    is_authenticated: bool = False
    avatar_url: str = ""

    @property
    def is_admin(self) -> bool:
        return bool(self.is_authenticated and self.role == "admin")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * ((4 - len(segment) % 4) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def _fetch_supabase_jwks(force_refresh: bool = False) -> dict[str, dict]:
    """Tải và lưu đệm public keys (JWKS) từ Supabase Auth để xác minh chữ ký ES256 (Google OAuth)."""
    now = time.time()
    cached_keys = _JWKS_CACHE.get("keys")
    fetched_at = float(_JWKS_CACHE.get("fetched_at") or 0.0)
    if not force_refresh and isinstance(cached_keys, dict) and cached_keys and (now - fetched_at) < _JWKS_TTL_SECONDS:
        return cached_keys

    supabase_url = os.getenv("SUPABASE_URL", DEFAULT_SUPABASE_URL).strip().rstrip("/")
    jwks_url = f"{supabase_url}/auth/v1/.well-known/jwks.json"
    try:
        req = urllib.request.Request(jwks_url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=3.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        keys_by_kid: dict[str, dict] = {}
        for jwk in data.get("keys", []):
            if isinstance(jwk, dict) and jwk.get("kty") == "EC":
                kid = str(jwk.get("kid") or "default")
                keys_by_kid[kid] = jwk
        if keys_by_kid:
            _JWKS_CACHE["keys"] = keys_by_kid
            _JWKS_CACHE["fetched_at"] = now
            return keys_by_kid
    except Exception as exc:
        logger.warning("Không thể tải Supabase JWKS từ %s: %s", jwks_url, exc)
    return cached_keys if isinstance(cached_keys, dict) else {}


def _verify_es256_signature(signing_input: bytes, sig_bytes: bytes, header: dict) -> bool:
    """Xác minh chữ ký ECDSA P-256 (ES256) chuẩn RFC 7518 cho Supabase OAuth JWT."""
    if len(sig_bytes) != 64:
        return False
    try:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
    except Exception as exc:
        logger.warning("Thiếu thư viện cryptography để xác minh ES256: %s", exc)
        return False

    kid = str(header.get("kid") or "")
    keys_by_kid = _fetch_supabase_jwks(force_refresh=False)
    jwk = keys_by_kid.get(kid) if kid else (next(iter(keys_by_kid.values()), None))
    if jwk is None and kid:
        keys_by_kid = _fetch_supabase_jwks(force_refresh=True)
        jwk = keys_by_kid.get(kid)
    if not jwk or not jwk.get("x") or not jwk.get("y"):
        return False

    try:
        x_int = int.from_bytes(_b64url_decode(str(jwk["x"])), "big")
        y_int = int.from_bytes(_b64url_decode(str(jwk["y"])), "big")
        pub_key = ec.EllipticCurvePublicNumbers(x_int, y_int, ec.SECP256R1()).public_key()
        r_int = int.from_bytes(sig_bytes[:32], "big")
        s_int = int.from_bytes(sig_bytes[32:], "big")
        der_sig = encode_dss_signature(r_int, s_int)
        pub_key.verify(der_sig, signing_input, ec.ECDSA(hashes.SHA256()))
        return True
    except Exception:
        return False


def decode_supabase_jwt(token: str) -> Optional[dict]:
    """Giải mã và xác minh Supabase JWT token (hỗ trợ cả ES256 JWKS của OAuth lẫn HS256 JWT Secret)."""
    parts = token.split(".")
    if len(parts) != 3:
        return None

    header_b64, payload_b64, sig_b64 = parts
    secret = os.getenv("SUPABASE_JWT_SECRET", "").strip()

    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        return None

    alg = str(header.get("alg") or "").upper()
    # Chặn đứng tấn công JWT alg="none" hoặc token không có chữ ký
    if not alg or alg == "NONE" or not sig_b64.strip():
        logger.warning("🚨 Từ chối JWT không có chữ ký hoặc alg=none.")
        return None

    signing_input = f"{header_b64}.{payload_b64}".encode("utf-8")
    try:
        actual_sig = _b64url_decode(sig_b64)
    except Exception:
        return None

    if alg == "ES256":
        # Supabase Auth đời mới ký Google OAuth token bằng cặp khóa bất đối xứng ES256 (P-256)
        if not _verify_es256_signature(signing_input, actual_sig, header):
            logger.warning("🚨 Từ chối JWT ES256 có chữ ký không khớp Supabase JWKS.")
            return None
    elif secret:
        if alg != "HS256":
            logger.warning("🚨 Từ chối JWT sai thuật toán (%s).", alg)
            return None
        expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
        if not hmac.compare_digest(expected_sig, actual_sig):
            logger.warning("🚨 Từ chối JWT HS256 có chữ ký không hợp lệ.")
            return None

    # Kiểm tra hạn sử dụng token (exp)
    exp = payload.get("exp")
    if isinstance(exp, (int, float)) and exp < time.time():
        logger.warning("🚨 JWT đã hết hạn.")
        return None

    return payload


def _derive_name_from_email(email: str) -> str:
    prefix = email.split("@")[0].replace(".", " ").replace("_", " ").replace("-", " ")
    return " ".join(w.capitalize() for w in prefix.split()) or "Người dùng"


def get_current_user(request: Request) -> AuthUser:
    """
    FastAPI Dependency trích xuất người dùng hiện tại từ:
    1. Header `Authorization: Bearer <supabase_jwt>`
    2. Query param `?token=<supabase_jwt>` (dùng cho link tải file `/export`)
    3. Header `X-User-Email` (chế độ đăng nhập email/password cục bộ)
    4. Mặc định trả về Guest User nếu chưa đăng nhập (tương thích ngược).
    """
    token = ""
    auth_header = request.headers.get("Authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
    elif request.query_params.get("token"):
        token = request.query_params.get("token", "").strip()

    if token:
        payload = decode_supabase_jwt(token)
        if not payload:
            raise HTTPException(status_code=401, detail="Phiên đăng nhập không hợp lệ hoặc đã hết hạn. Vui lòng đăng nhập lại.")

        meta = payload.get("user_metadata") or {}
        app_meta = payload.get("app_metadata") or {}
        email = (payload.get("email") or meta.get("email") or "").strip().lower()
        uid = str(payload.get("sub") or email or "supabase_user")
        name = meta.get("full_name") or meta.get("name") or _derive_name_from_email(email or "user@securedoc.ai")
        avatar_url = str(meta.get("avatar_url") or meta.get("picture") or "").strip()[:512]
        # Không bao giờ tin cậy user_metadata.role (do user tự chỉnh sửa được); chỉ tin cậy ADMIN_EMAILS hoặc app_metadata.role=="admin"
        is_admin = (email in _get_admin_emails()) or (app_meta.get("role") == "admin")
        role = "admin" if is_admin else "lawyer"
        return AuthUser(
            id=uid,
            email=email or f"{uid}@securedoc.ai",
            name=name,
            role=role,
            is_authenticated=True,
            avatar_url=avatar_url,
        )

    # Fallback nhẹ cho tài khoản đăng nhập cục bộ (X-User-Email)
    local_email = unquote(request.headers.get("X-User-Email", "")).strip().lower()
    if local_email and "@" in local_email:
        local_name = unquote(request.headers.get("X-User-Name", "")).strip() or _derive_name_from_email(local_email)
        uid = "local_" + hashlib.sha256(local_email.encode("utf-8")).hexdigest()[:16]
        is_prod_strict = bool((os.getenv("RENDER") or os.getenv("ENV", "").lower() == "production") and os.getenv("SUPABASE_JWT_SECRET", "").strip())
        role = "admin" if (not is_prod_strict and local_email in _get_admin_emails()) else "lawyer"
        return AuthUser(
            id=uid,
            email=local_email,
            name=local_name,
            role=role,
            is_authenticated=True,
        )

    # Mỗi trình duyệt khách (chưa đăng nhập) có mã định danh ẩn danh riêng X-Guest-Id để cách ly hoàn toàn lịch sử giữa các máy khách
    raw_guest_id = request.headers.get("X-Guest-Id", "").strip()
    if re.fullmatch(r"guest_[a-fA-F0-9]{12,32}", raw_guest_id):
        guest_uid = raw_guest_id.lower()
    else:
        guest_uid = "guest"

    return AuthUser(
        id=guest_uid,
        email="guest@securedoc.ai",
        name="Guest",
        role="lawyer",
        is_authenticated=False,
    )


def require_admin(user: AuthUser = Depends(get_current_user)) -> AuthUser:
    """Bảo vệ các API quản trị (Xóa Cache, Nạp/Cào Luật RAG): Bắt buộc đã đăng nhập VÀ có quyền Admin."""
    if not user.is_authenticated:
        raise HTTPException(401, "Vui lòng đăng nhập tài khoản Admin để thực hiện thao tác quản trị này.")
    if user.role != "admin":
        raise HTTPException(403, "Chức năng quản trị này chỉ dành cho tài khoản Admin.")
    return user


def canonical_email_owner_id(email: str) -> str:
    """Sinh mã định danh ổn định theo email (khớp với định dạng local_<sha256[:16]> khi fallback X-User-Email)."""
    norm = (email or "").strip().lower()
    if not norm or "@" not in norm:
        return ""
    return "local_" + hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def get_user_owner_ids(user: AuthUser) -> list[str]:
    """Trả về danh sách các owner_id hợp lệ thuộc quyền sở hữu của user (hợp nhất UUID JWT + mã email cũ cho user đã xác thực)."""
    ids = [user.id]
    if user.is_authenticated and not str(user.id).startswith("local_") and user.email:
        email_owner = canonical_email_owner_id(user.email)
        if email_owner and email_owner not in ids:
            ids.append(email_owner)
    return ids


def can_access_session(session: dict, user: AuthUser) -> bool:
    """
    Kiểm tra quyền sở hữu phiên thẩm định (User & Guest Isolation tuyệt đối):
    - User đã xác thực bằng Supabase JWT (Google OAuth / mật khẩu) được quyền truy cập cả phiên lưu theo
      Supabase UUID lẫn phiên cũ lưu theo mã email `local_<hash>` của chính email đã xác minh đó.
    - Trình duyệt khách có X-Guest-Id riêng chỉ thấy đúng phiên do chính trình duyệt đó tạo.
    """
    owner_id = session.get("owner_id")
    if user.is_authenticated:
        return owner_id in get_user_owner_ids(user)
    if user.id != "guest":
        # Trình duyệt khách có X-Guest-Id riêng -> chỉ thấy đúng phiên do chính trình duyệt đó tạo
        return owner_id == user.id
    return not owner_id or owner_id == "guest"
