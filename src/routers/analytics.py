"""
SecureDoc AI — Analytics & Observability Router
Endpoints for system health, telemetry tracing, cache metrics, and available models.
"""
import os
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from src.auth import AuthUser, get_current_user, require_admin
from src.database import check_db_health, db_upsert_user, db_get_user_by_email
from src.email_validator import validate_email_address
from src.legal_kb import get_rag_engine
from src.llm import check_ollama_status, get_nvidia_status
from src.cache import get_semantic_cache
from src.telemetry import get_telemetry, is_langfuse_enabled
from src.ingestion import is_mistral_ocr_enabled
from src.pgvector_store import get_pgvector_status
from src.config import MODELS, has_nvidia_key, has_openrouter_key, is_production_env
from src.routers.audit import get_guest_remaining_uses, GUEST_FREE_LIMIT

router = APIRouter(tags=["Analytics & Observability"])


class EmailValidateRequest(BaseModel):
    email: str


@router.post("/api/auth/validate-email")
def api_validate_email(req: EmailValidateRequest):
    """Kiểm tra chuẩn tài khoản Google / Email doanh nghiệp thật trước khi gửi mã xác nhận"""
    return validate_email_address(req.email, check_dns=True)


@router.get("/api/auth/config")
def api_auth_config():
    """Trả về cấu hình công khai Supabase (nếu có SUPABASE_ANON_KEY để gửi email xác thực thật)"""
    return {
        "supabase_url": os.getenv("SUPABASE_URL", "https://iodflivbxuklkupfphsu.supabase.co").strip(),
        "supabase_anon_key": os.getenv("SUPABASE_ANON_KEY", "").strip(),
        "real_email_verification_enabled": bool(os.getenv("SUPABASE_ANON_KEY", "").strip()),
    }


class ProfileSyncRequest(BaseModel):
    email: str
    name: str


@router.post("/api/auth/sync-profile")
async def api_sync_profile(req: ProfileSyncRequest):
    """Lưu tên hiển thị thật của người dùng vào Database để đồng bộ xuyên trình duyệt / InPrivate"""
    email = (req.email or "").strip().lower()
    name = (req.name or "").strip()
    if email and name:
        await db_upsert_user(email=email, username=name, overwrite_name=True)
    return {"status": "ok"}


@router.get("/api/auth/me")
async def get_auth_me(request: Request, user: AuthUser = Depends(get_current_user)):
    """Xác thực & đồng bộ hồ sơ người dùng hiện tại từ Supabase JWT / Database"""
    resolved_name = user.name
    resolved_avatar = user.avatar_url or ""
    if user.is_authenticated:
        db_user = await db_get_user_by_email(user.email)
        if db_user:
            if db_user.get("username"):
                # Ưu tiên tên thật đã đăng ký trong Database nếu client chỉ suy diễn từ tiền tố email
                email_prefix = user.email.split("@")[0].lower()
                if user.name.lower().replace(" ", "") == email_prefix:
                    resolved_name = db_user["username"]
            if not resolved_avatar and db_user.get("avatar_url"):
                resolved_avatar = db_user["avatar_url"]
        await db_upsert_user(
            email=user.email,
            username=resolved_name,
            role=user.role,
            avatar_url=resolved_avatar or None,
        )
    return {
        "id": user.id,
        "email": user.email,
        "name": resolved_name,
        "role": user.role,
        "avatar_url": resolved_avatar,
        "is_authenticated": user.is_authenticated,
        "guest_remaining_uses": None if user.is_authenticated else get_guest_remaining_uses(request),
        "guest_limit": GUEST_FREE_LIMIT,
    }


@router.get("/api/health")
async def health_check(user: AuthUser = Depends(get_current_user)):
    """Kiểm tra tình trạng vận hành hệ thống (Production public chỉ trả tối giản, Admin/Local trả chi tiết)"""
    db_health = await check_db_health()
    if is_production_env() and not user.is_admin:
        return {"status": "online"}

    rag_engine = get_rag_engine()
    ollama_ok = check_ollama_status()
    cache_stats = get_semantic_cache().get_stats()
    telemetry_summary = get_telemetry().get_summary()
    pgvec_status = await get_pgvector_status()
    sentry_dsn = os.getenv("SENTRY_DSN", "").strip().strip('"').strip("'")
    sentry_active = bool(sentry_dsn) and not sentry_dsn.lower().startswith(("your_", "replace_", "changeme"))

    return {
        "status": "online",
        "service": "SecureDoc AI Enterprise",
        "database": db_health,
        "ollama_local": "available" if ollama_ok else "offline",
        "vector_rag_laws_count": len(rag_engine.documents),
        "semantic_cache": cache_stats,
        "telemetry": telemetry_summary,
        "integrations": {
            "langfuse_enabled": is_langfuse_enabled(),
            "sentry_enabled": sentry_active,
            "mistral_ocr_enabled": is_mistral_ocr_enabled(),
            "reranker": rag_engine.get_reranker_status(),
            "nvidia_nim": get_nvidia_status(),
            "pgvector": pgvec_status,
        },
    }


@router.get("/api/telemetry")
def api_get_telemetry(user: AuthUser = Depends(get_current_user)):
    """Xem số liệu AI Observability: Token usage, Cost ($), p95 Latency (Production yêu cầu Admin)"""
    if is_production_env() and not user.is_admin:
        from fastapi import HTTPException
        raise HTTPException(403, "Chỉ Admin mới có quyền xem Telemetry trên Production.")
    return get_telemetry().get_summary()


@router.get("/api/cache/stats")
def api_get_cache_stats(user: AuthUser = Depends(get_current_user)):
    """Xem thống kê tỷ lệ trúng Semantic Cache (Production yêu cầu Admin)"""
    if is_production_env() and not user.is_admin:
        from fastapi import HTTPException
        raise HTTPException(403, "Chỉ Admin mới có quyền xem Cache Stats trên Production.")
    return get_semantic_cache().get_stats()


@router.post("/api/cache/clear")
def api_clear_cache(_admin: AuthUser = Depends(require_admin)):
    """Xóa bộ nhớ đệm ngữ nghĩa & cache thẩm định tài liệu (Chỉ dành cho Admin)"""
    get_semantic_cache().clear()
    from src.analyzer import _AUDIT_RESULT_CACHE, _AUDIT_CACHE_LOCK
    with _AUDIT_CACHE_LOCK:
        _AUDIT_RESULT_CACHE.clear()
    return {"status": "cleared"}


@router.get("/api/models")
def list_models():
    """Danh sách các model hiển thị trên UI (Gemini + NVIDIA NIM Open-Weight + OpenRouter + Qwen Local; Cohere & Guardrail/GLiNER2 chạy ngầm backend)"""
    ollama_ready = check_ollama_status()
    nvidia_ready = has_nvidia_key()
    openrouter_ready = has_openrouter_key()
    result = []
    for m in MODELS:
        item = dict(m)
        prov = item.get("provider")
        if prov == "ollama":
            item["available"] = ollama_ready
        elif prov == "nvidia":
            item["available"] = nvidia_ready
        elif prov == "openrouter":
            item["available"] = openrouter_ready
        else:
            item["available"] = True
        result.append(item)
    return result
