"""
SecureDoc AI — User Workspace Settings Router (Encrypted BYOK API Keys & Agent/Skill Files)
Đồng bộ xuyên thiết bị cho người dùng đã đăng nhập bằng mã hóa Fernet (AES) trên Supabase/SQLite.
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.auth import AuthUser, get_current_user, get_user_owner_ids
from src.crypto_vault import (
    PROVIDER_DEFAULT_MODELS,
    detect_provider_from_key,
    encrypt_secret,
    mask_api_key,
)
from src.database import (
    db_add_user_agent,
    db_add_user_key,
    db_clear_user_agents,
    db_clear_user_keys,
    db_delete_user_agent,
    db_delete_user_key,
    db_list_user_agents,
    db_list_user_keys,
    db_toggle_user_agent,
)

router = APIRouter(tags=["Workspace Settings (BYOK & Agents)"])

MAX_AGENT_FILE_BYTES = 2 * 1024 * 1024  # 2 MB mỗi file Agent / Skill
ALLOWED_AGENT_EXTS = {".md", ".txt", ".json", ".yaml", ".yml"}
MAX_KEYS_PER_USER = 20
MAX_AGENTS_PER_USER = 20


class AddKeyRequest(BaseModel):
    api_key: str
    model_id: str = ""
    base_url: str = ""


class ToggleAgentRequest(BaseModel):
    enabled: bool


def _require_auth(user: AuthUser) -> AuthUser:
    if not user.is_authenticated:
        raise HTTPException(401, "Vui lòng đăng nhập để đồng bộ API Keys và Agent Skills lên tài khoản.")
    return user


@router.get("/api/workspace/settings")
async def get_workspace_settings(user: AuthUser = Depends(get_current_user)):
    """Lấy danh sách BYOK API Keys (đã che) và file Agent/Skill đã nạp của user."""
    if not user.is_authenticated:
        return {"synced": False, "keys": [], "agents": []}
    owner_ids = get_user_owner_ids(user)
    keys = await db_list_user_keys(owner_ids)
    agents = await db_list_user_agents(owner_ids, include_content=False)
    return {"synced": True, "keys": keys, "agents": agents}


@router.post("/api/workspace/keys")
async def add_workspace_key(req: AddKeyRequest, user: AuthUser = Depends(get_current_user)):
    """Tự nhận diện hãng từ tiền tố API Key, mã hóa Fernet (AES) và lưu đồng bộ vào tài khoản."""
    _require_auth(user)
    raw_key = (req.api_key or "").strip()
    if len(raw_key) < 8:
        raise HTTPException(400, "API Key không hợp lệ hoặc quá ngắn.")

    existing = await db_list_user_keys(get_user_owner_ids(user))
    if len(existing) >= MAX_KEYS_PER_USER:
        raise HTTPException(400, f"Mỗi tài khoản tối đa {MAX_KEYS_PER_USER} API Keys.")

    base_url = (req.base_url or "").strip()
    if base_url and not base_url.lower().startswith(("https://", "http://")):
        raise HTTPException(400, "Base URL phải bắt đầu bằng https:// hoặc http://")

    provider = detect_provider_from_key(raw_key, base_url=base_url)
    model_id = (req.model_id or "").strip() or PROVIDER_DEFAULT_MODELS.get(provider, "gpt-4o")
    if len(model_id) > 128:
        raise HTTPException(400, "Tên Model ID quá dài (tối đa 128 ký tự).")

    enc = encrypt_secret(raw_key)
    masked = mask_api_key(raw_key)
    rec = await db_add_user_key(
        key_id=f"bk_{uuid.uuid4().hex[:12]}",
        owner_id=user.id,
        provider=provider,
        model_id=model_id,
        base_url=base_url,
        encrypted_key=enc,
        key_masked=masked,
        created_at=time.time(),
    )
    return rec


@router.delete("/api/workspace/keys/{key_id}")
async def delete_workspace_key(key_id: str, user: AuthUser = Depends(get_current_user)):
    _require_auth(user)
    ok = await db_delete_user_key(get_user_owner_ids(user), key_id)
    if not ok:
        raise HTTPException(404, "Không tìm thấy API Key này.")
    return {"deleted": True, "id": key_id}


@router.delete("/api/workspace/keys")
async def clear_workspace_keys(user: AuthUser = Depends(get_current_user)):
    _require_auth(user)
    count = await db_clear_user_keys(get_user_owner_ids(user))
    return {"deleted": count}


@router.post("/api/workspace/agents")
async def upload_workspace_agent(
    file: UploadFile = File(...),
    user: AuthUser = Depends(get_current_user),
):
    """Nạp tệp Agent / Skill (.md, .txt, .json, .yaml, .yml, tối đa 2 MB) từ GitHub/máy tính."""
    _require_auth(user)
    existing = await db_list_user_agents(get_user_owner_ids(user), include_content=False)
    if len(existing) >= MAX_AGENTS_PER_USER:
        raise HTTPException(400, f"Mỗi tài khoản tối đa {MAX_AGENTS_PER_USER} tệp Agent/Skill.")

    raw_name = Path((file.filename or "agent.md").strip()).name
    ext = Path(raw_name).suffix.lower()
    if ext not in ALLOWED_AGENT_EXTS:
        raise HTTPException(400, "Chỉ hỗ trợ tệp Agent/Skill định dạng .md, .txt, .json, .yaml, .yml")

    data = await file.read()
    if len(data) < 5:
        raise HTTPException(400, "Tệp Agent/Skill bị rỗng.")
    if len(data) > MAX_AGENT_FILE_BYTES:
        raise HTTPException(413, "Tệp Agent/Skill vượt quá giới hạn tối đa 2 MB.")

    try:
        content = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = data.decode("utf-8", errors="ignore")

    if not content.strip():
        raise HTTPException(400, "Tệp không chứa nội dung văn bản hợp lệ.")

    rec = await db_add_user_agent(
        agent_id=f"ag_{uuid.uuid4().hex[:12]}",
        owner_id=user.id,
        name=raw_name[:200],
        file_ext=ext.lstrip(".").upper(),
        size_bytes=len(data),
        content=content,
        created_at=time.time(),
    )
    return rec


@router.patch("/api/workspace/agents/{agent_id}")
async def toggle_workspace_agent(agent_id: str, req: ToggleAgentRequest, user: AuthUser = Depends(get_current_user)):
    _require_auth(user)
    ok = await db_toggle_user_agent(get_user_owner_ids(user), agent_id, enabled=req.enabled)
    if not ok:
        raise HTTPException(404, "Không tìm thấy tệp Agent/Skill này.")
    return {"id": agent_id, "enabled": bool(req.enabled)}


@router.delete("/api/workspace/agents/{agent_id}")
async def delete_workspace_agent(agent_id: str, user: AuthUser = Depends(get_current_user)):
    _require_auth(user)
    ok = await db_delete_user_agent(get_user_owner_ids(user), agent_id)
    if not ok:
        raise HTTPException(404, "Không tìm thấy tệp Agent/Skill này.")
    return {"deleted": True, "id": agent_id}


@router.delete("/api/workspace/agents")
async def clear_workspace_agents(user: AuthUser = Depends(get_current_user)):
    _require_auth(user)
    count = await db_clear_user_agents(get_user_owner_ids(user))
    return {"deleted": count}
