# src/database.py — SQLAlchemy 2.0 Async Database Connection
"""
Quản lý kết nối cơ sở dữ liệu bất đồng bộ (Async Database Engine):
- Hỗ trợ cả PostgreSQL (chế độ Production / Cloud) và SQLite Async (chế độ Local / Test).
- Tự động fallback mượt mà nếu môi trường chưa cài PostgreSQL.
"""

import os
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List
from dotenv import load_dotenv

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy import select, delete, text

from src.models import Base, User, AuditSession, HITLFeedback, UserApiKey, UserAgentSkill

load_dotenv()
logger = logging.getLogger("securedoc.database")

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Lấy DATABASE_URL từ .env, nếu không có thì dùng SQLite Async mặc định
DEFAULT_SQLITE_URL = f"sqlite+aiosqlite:///{DATA_DIR / 'securedoc.db'}"
RAW_DB_URL = os.getenv("DATABASE_URL", "").strip()

if RAW_DB_URL:
    # Chuẩn hóa postgres:// hoặc postgresql:// thành postgresql+asyncpg://
    if RAW_DB_URL.startswith("postgres://"):
        DB_URL = RAW_DB_URL.replace("postgres://", "postgresql+asyncpg://", 1)
    elif RAW_DB_URL.startswith("postgresql://") and "+asyncpg" not in RAW_DB_URL:
        DB_URL = RAW_DB_URL.replace("postgresql://", "postgresql+asyncpg://", 1)
    else:
        DB_URL = RAW_DB_URL
else:
    DB_URL = DEFAULT_SQLITE_URL

engine = create_async_engine(
    DB_URL,
    echo=False,
    future=True,
    pool_pre_ping=True,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


async def _ensure_audit_session_columns(target_engine) -> None:
    """Thêm cột mới an toàn cho cả PostgreSQL (tránh abort transaction) và SQLite (mỗi lệnh 1 transaction riêng)."""
    is_pg = "postgresql" in str(target_engine.url)
    stmts = (
        [
            "ALTER TABLE audit_sessions ADD COLUMN IF NOT EXISTS owner_id VARCHAR(128)",
            "ALTER TABLE audit_sessions ADD COLUMN IF NOT EXISTS doc_context TEXT",
            "ALTER TABLE audit_sessions ADD COLUMN IF NOT EXISTS pinned BOOLEAN DEFAULT FALSE",
            "ALTER TABLE audit_sessions ADD COLUMN IF NOT EXISTS project VARCHAR(80) DEFAULT ''",
            "ALTER TABLE users ADD COLUMN IF NOT EXISTS avatar_url VARCHAR(512)",
        ]
        if is_pg
        else [
            "ALTER TABLE audit_sessions ADD COLUMN owner_id VARCHAR(128)",
            "ALTER TABLE audit_sessions ADD COLUMN doc_context TEXT",
            "ALTER TABLE audit_sessions ADD COLUMN pinned BOOLEAN DEFAULT 0",
            "ALTER TABLE audit_sessions ADD COLUMN project VARCHAR(80) DEFAULT ''",
            "ALTER TABLE users ADD COLUMN avatar_url VARCHAR(512)",
        ]
    )
    for sql in stmts:
        try:
            async with target_engine.begin() as conn:
                await conn.execute(text(sql))
        except Exception:
            pass


async def init_db():
    """Khởi tạo bảng cơ sở dữ liệu khi khởi động máy chủ (có Failover thực sự sang SQLite khi Cloud DB lỗi)"""
    global engine, AsyncSessionLocal, DB_URL
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        await _ensure_audit_session_columns(engine)
        logger.info(f"✅ Cơ sở dữ liệu khởi tạo thành công: {DB_URL.split('@')[-1] if '@' in DB_URL else DB_URL}")
    except Exception as e:
        logger.error(f"❌ Lỗi khi khởi tạo cơ sở dữ liệu ({e}), thực hiện chuyển mạch dự phòng sang SQLite...")
        if DB_URL != DEFAULT_SQLITE_URL:
            DB_URL = DEFAULT_SQLITE_URL
            engine = create_async_engine(DB_URL, echo=False, future=True, pool_pre_ping=True)
            AsyncSessionLocal = async_sessionmaker(
                bind=engine,
                class_=AsyncSession,
                expire_on_commit=False,
                autocommit=False,
                autoflush=False,
            )
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            await _ensure_audit_session_columns(engine)
            logger.info("✅ Đã chuyển mạch dự phòng sang SQLite Async thành công!")


# ================= CÁC HÀM TIỆN ÍCH LƯU TRỮ VÀ TRUY VẤN NHANH =================

async def db_get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    """Lấy hồ sơ người dùng theo email từ bảng users (tự bổ sung avatar Google từ auth.users trên Supabase nếu trống)."""
    try:
        norm_email = email.strip().lower()
        async with AsyncSessionLocal() as db:
            result = await db.execute(select(User).where(User.email == norm_email))
            u = result.scalar_one_or_none()
            avatar_url = (getattr(u, "avatar_url", "") or "").strip() if u else ""

            if not avatar_url and "postgresql" in str(engine.url):
                try:
                    auth_res = await db.execute(
                        text(
                            "SELECT COALESCE(raw_user_meta_data->>'avatar_url', raw_user_meta_data->>'picture', '') "
                            "FROM auth.users WHERE LOWER(email) = :em LIMIT 1"
                        ),
                        {"em": norm_email},
                    )
                    sb_avatar = str(auth_res.scalar() or "").strip()[:512]
                    if sb_avatar:
                        avatar_url = sb_avatar
                        if u:
                            u.avatar_url = sb_avatar
                            await db.commit()
                except Exception:
                    pass

            if u:
                return {
                    "id": u.id,
                    "username": u.username,
                    "email": u.email,
                    "role": u.role,
                    "avatar_url": avatar_url,
                }
            return None
    except Exception as e:
        logger.warning(f"Không thể truy vấn user từ DB ({e})")
        return None


async def db_upsert_user(
    email: str,
    username: str,
    role: Optional[str] = None,
    overwrite_name: bool = False,
    avatar_url: Optional[str] = None,
) -> bool:
    """Đồng bộ thông tin người dùng đã xác thực vào bảng users"""
    try:
        norm_email = email.strip().lower()[:128]
        clean_avatar = (avatar_url or "").strip()[:512]
        async with AsyncSessionLocal() as db:
            result = await db.execute(select(User).where(User.email == norm_email))
            existing = result.scalar_one_or_none()
            if existing:
                if role:
                    existing.role = role
                if overwrite_name and username and username.strip():
                    existing.username = username.strip()[:64]
                if clean_avatar:
                    existing.avatar_url = clean_avatar
            else:
                db.add(
                    User(
                        username=(username or norm_email.split("@")[0]).strip()[:64],
                        email=norm_email,
                        role=role or "lawyer",
                        avatar_url=clean_avatar or None,
                    )
                )
            await db.commit()
            return True
    except Exception as e:
        logger.warning(f"Không thể đồng bộ user vào DB ({e})")
        return False


async def db_save_session(session_data: Dict[str, Any]) -> bool:
    """Lưu hoặc cập nhật thông tin phiên làm việc vào Database"""
    try:
        sid = session_data["id"]
        async with AsyncSessionLocal() as db:
            result = await db.execute(select(AuditSession).where(AuditSession.id == sid))
            existing = result.scalar_one_or_none()

            if existing:
                existing.owner_id = session_data.get("owner_id", existing.owner_id)
                existing.title = session_data.get("title", existing.title)
                existing.file_name = session_data.get("file_name", existing.file_name)
                existing.file_size = session_data.get("file_size", existing.file_size)
                existing.doc_context = session_data.get("doc_context", existing.doc_context)
                existing.pinned = bool(session_data.get("pinned", existing.pinned or False))
                existing.project = str(session_data.get("project", existing.project or "") or "")[:80]
                raw_audit = session_data.get("audit")
                audit = raw_audit if isinstance(raw_audit, dict) else {}
                existing.risk_score = audit.get("risk_score", existing.risk_score)
                existing.risk_level = audit.get("risk_level", existing.risk_level)
                existing.audit_data = raw_audit
                existing.pii_vault = session_data.get("pii_vault", existing.pii_vault)
                existing.messages = session_data.get("messages", existing.messages)
                existing.updated_at = session_data.get("updated", existing.updated_at)
            else:
                raw_audit = session_data.get("audit")
                audit = raw_audit if isinstance(raw_audit, dict) else {}
                new_session = AuditSession(
                    id=sid,
                    owner_id=session_data.get("owner_id"),
                    title=session_data.get("title", "Phiên thẩm định"),
                    file_name=session_data.get("file_name"),
                    file_size=session_data.get("file_size"),
                    doc_context=session_data.get("doc_context", ""),
                    pinned=bool(session_data.get("pinned", False)),
                    project=str(session_data.get("project") or "")[:80],
                    risk_score=audit.get("risk_score", 0),
                    risk_level=audit.get("risk_level", "LOW RISK"),
                    audit_data=raw_audit,
                    pii_vault=session_data.get("pii_vault"),
                    messages=session_data.get("messages", []),
                    updated_at=session_data.get("updated", 0.0),
                )
                db.add(new_session)

            await db.commit()
            return True
    except Exception as e:
        logger.warning(f"Không thể lưu session vào DB ({e})")
        return False


async def db_load_sessions(limit: int = 500) -> Dict[str, Dict[str, Any]]:
    """Nạp lại lịch sử các phiên làm việc từ PostgreSQL / SQLite lên bộ nhớ khi khởi động server (chống mất lịch sử sau khi Render redeploy)."""
    loaded: Dict[str, Dict[str, Any]] = {}
    try:
        async with AsyncSessionLocal() as db:
            stmt = select(AuditSession).order_by(AuditSession.updated_at.desc()).limit(limit)
            rows = (await db.execute(stmt)).scalars().all()
            for row in rows:
                audit_obj = row.audit_data if (isinstance(row.audit_data, dict) and row.audit_data) else None
                vault = row.pii_vault if isinstance(row.pii_vault, dict) else {}
                pii_counts: Dict[str, int] = {}
                _pii_prefixes = (
                    ("[PHONE_", "phone"),
                    ("[EMAIL_", "email"),
                    ("[ID_", "id"),
                    ("[BANK_", "bank"),
                    ("[TAX_", "tax"),
                    ("[PERSON_", "person"),
                    ("[ORG_", "org"),
                    ("[ADDR_", "addr"),
                )
                for tok in vault.keys():
                    if not isinstance(tok, str):
                        continue
                    for pfx, key in _pii_prefixes:
                        if tok.startswith(pfx):
                            pii_counts[key] = pii_counts.get(key, 0) + 1
                            break
                loaded[row.id] = {
                    "id": row.id,
                    "owner_id": row.owner_id or "guest",
                    "title": row.title or "Cuộc trò chuyện",
                    "file_name": row.file_name,
                    "file_size": row.file_size,
                    "doc_context": row.doc_context or "",
                    "pinned": bool(getattr(row, "pinned", False)),
                    "project": str(getattr(row, "project", "") or ""),
                    "audit": audit_obj,
                    "pii": pii_counts or None,
                    "pii_vault": vault,
                    "messages": row.messages if isinstance(row.messages, list) else [],
                    "updated": float(row.updated_at or row.created_at or 0.0),
                }
        if loaded:
            logger.info(f"✅ Đã khôi phục {len(loaded)} phiên lịch sử từ Database.")
    except Exception as e:
        logger.warning(f"Không thể nạp lịch sử session từ DB ({e})")
    return loaded


async def db_save_feedback(session_id: str, rating: str, message_index: int = -1, user_correction: str = "", original_text: str = "") -> bool:
    """Lưu phản hồi Human-in-the-Loop (HITL) vào Database (kiểm tra session tồn tại tránh lỗi Foreign Key mồ côi)"""
    try:
        async with AsyncSessionLocal() as db:
            exists = await db.execute(select(AuditSession.id).where(AuditSession.id == session_id))
            if exists.scalar_one_or_none() is None:
                logger.info(f"Bỏ qua lưu HITL feedback vào DB vì session '{session_id}' chưa tồn tại trong bảng cha.")
                return False
            fb = HITLFeedback(
                session_id=session_id,
                message_index=message_index,
                rating=rating,
                user_correction=user_correction,
                ai_original_text=original_text,
            )
            db.add(fb)
            await db.commit()
            return True
    except Exception as e:
        logger.warning(f"Không thể lưu HITL feedback vào DB ({e})")
        return False


async def db_delete_sessions(session_ids: Optional[List[str]] = None) -> bool:
    """Xóa đồng bộ các phiên làm việc trong Database"""
    try:
        async with AsyncSessionLocal() as db:
            if session_ids is None:
                await db.execute(delete(HITLFeedback))
                await db.execute(delete(AuditSession))
            elif session_ids:
                await db.execute(delete(HITLFeedback).where(HITLFeedback.session_id.in_(session_ids)))
                await db.execute(delete(AuditSession).where(AuditSession.id.in_(session_ids)))
            await db.commit()
            return True
    except Exception as e:
        logger.warning(f"Không thể xóa session trong DB ({e})")
        return False


async def check_db_health() -> Dict[str, Any]:
    """Kiểm tra tình trạng sức khỏe kết nối cơ sở dữ liệu"""
    try:
        async with AsyncSessionLocal() as db:
            await db.execute(select(1))
            return {"status": "healthy", "engine": DB_URL.split("://")[0]}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


# ================= USER WORKSPACE SETTINGS (ENCRYPTED BYOK KEYS & AGENT SKILLS) =================

def _normalize_owner_ids(owner_id: str | List[str]) -> List[str]:
    if isinstance(owner_id, (list, tuple, set)):
        return [str(x) for x in owner_id if x]
    return [str(owner_id)] if owner_id else []


async def db_list_user_keys(owner_id: str | List[str]) -> List[Dict[str, Any]]:
    ids = _normalize_owner_ids(owner_id)
    if not ids:
        return []
    try:
        async with AsyncSessionLocal() as db:
            stmt = select(UserApiKey).where(UserApiKey.owner_id.in_(ids)).order_by(UserApiKey.created_at.desc())
            rows = (await db.execute(stmt)).scalars().all()
            return [
                {
                    "id": r.id,
                    "provider": r.provider,
                    "model_id": r.model_id,
                    "base_url": r.base_url or "",
                    "key_masked": r.key_masked,
                    "created_at": float(r.created_at or 0.0),
                }
                for r in rows
            ]
    except Exception as e:
        logger.warning("Không thể đọc user_api_keys (%s)", e)
        return []


async def db_add_user_key(
    key_id: str,
    owner_id: str,
    provider: str,
    model_id: str,
    base_url: str,
    encrypted_key: str,
    key_masked: str,
    created_at: float,
) -> Dict[str, Any]:
    async with AsyncSessionLocal() as db:
        row = UserApiKey(
            id=key_id,
            owner_id=owner_id,
            provider=provider[:32],
            model_id=model_id[:128],
            base_url=(base_url or "")[:256],
            encrypted_key=encrypted_key,
            key_masked=key_masked[:64],
            created_at=created_at,
        )
        db.add(row)
        await db.commit()
    return {
        "id": key_id,
        "provider": provider[:32],
        "model_id": model_id[:128],
        "base_url": (base_url or "")[:256],
        "key_masked": key_masked[:64],
        "created_at": created_at,
    }


async def db_get_user_key_secret(owner_id: str | List[str], key_id: str) -> Optional[Dict[str, Any]]:
    ids = _normalize_owner_ids(owner_id)
    if not ids:
        return None
    try:
        async with AsyncSessionLocal() as db:
            stmt = select(UserApiKey).where(UserApiKey.id == key_id, UserApiKey.owner_id.in_(ids))
            row = (await db.execute(stmt)).scalar_one_or_none()
            if not row:
                return None
            return {
                "id": row.id,
                "provider": row.provider,
                "model_id": row.model_id,
                "base_url": row.base_url or "",
                "encrypted_key": row.encrypted_key,
            }
    except Exception as e:
        logger.warning("Không thể tải user_api_key (%s)", e)
        return None


async def db_delete_user_key(owner_id: str | List[str], key_id: str) -> bool:
    ids = _normalize_owner_ids(owner_id)
    if not ids:
        return False
    async with AsyncSessionLocal() as db:
        res = await db.execute(delete(UserApiKey).where(UserApiKey.id == key_id, UserApiKey.owner_id.in_(ids)))
        await db.commit()
        return bool(res.rowcount)


async def db_clear_user_keys(owner_id: str | List[str]) -> int:
    ids = _normalize_owner_ids(owner_id)
    if not ids:
        return 0
    async with AsyncSessionLocal() as db:
        res = await db.execute(delete(UserApiKey).where(UserApiKey.owner_id.in_(ids)))
        await db.commit()
        return int(res.rowcount or 0)


async def db_list_user_agents(owner_id: str | List[str], include_content: bool = False) -> List[Dict[str, Any]]:
    ids = _normalize_owner_ids(owner_id)
    if not ids:
        return []
    try:
        async with AsyncSessionLocal() as db:
            stmt = select(UserAgentSkill).where(UserAgentSkill.owner_id.in_(ids)).order_by(UserAgentSkill.created_at.desc())
            rows = (await db.execute(stmt)).scalars().all()
            out = []
            for r in rows:
                item = {
                    "id": r.id,
                    "name": r.name,
                    "file_ext": r.file_ext,
                    "size_bytes": int(r.size_bytes or 0),
                    "enabled": bool(r.enabled),
                    "created_at": float(r.created_at or 0.0),
                }
                if include_content:
                    item["content"] = r.content or ""
                out.append(item)
            return out
    except Exception as e:
        logger.warning("Không thể đọc user_agent_skills (%s)", e)
        return []


async def db_add_user_agent(
    agent_id: str,
    owner_id: str,
    name: str,
    file_ext: str,
    size_bytes: int,
    content: str,
    created_at: float,
) -> Dict[str, Any]:
    async with AsyncSessionLocal() as db:
        row = UserAgentSkill(
            id=agent_id,
            owner_id=owner_id,
            name=name[:200],
            file_ext=file_ext[:16],
            size_bytes=size_bytes,
            content=content,
            enabled=True,
            created_at=created_at,
        )
        db.add(row)
        await db.commit()
    return {
        "id": agent_id,
        "name": name[:200],
        "file_ext": file_ext[:16],
        "size_bytes": size_bytes,
        "enabled": True,
        "created_at": created_at,
    }


async def db_toggle_user_agent(owner_id: str | List[str], agent_id: str, enabled: bool) -> bool:
    ids = _normalize_owner_ids(owner_id)
    if not ids:
        return False
    async with AsyncSessionLocal() as db:
        stmt = select(UserAgentSkill).where(UserAgentSkill.id == agent_id, UserAgentSkill.owner_id.in_(ids))
        row = (await db.execute(stmt)).scalar_one_or_none()
        if not row:
            return False
        row.enabled = bool(enabled)
        await db.commit()
        return True


async def db_delete_user_agent(owner_id: str | List[str], agent_id: str) -> bool:
    ids = _normalize_owner_ids(owner_id)
    if not ids:
        return False
    async with AsyncSessionLocal() as db:
        res = await db.execute(delete(UserAgentSkill).where(UserAgentSkill.id == agent_id, UserAgentSkill.owner_id.in_(ids)))
        await db.commit()
        return bool(res.rowcount)


async def db_clear_user_agents(owner_id: str | List[str]) -> int:
    ids = _normalize_owner_ids(owner_id)
    if not ids:
        return 0
    async with AsyncSessionLocal() as db:
        res = await db.execute(delete(UserAgentSkill).where(UserAgentSkill.owner_id.in_(ids)))
        await db.commit()
        return int(res.rowcount or 0)


async def db_get_active_agent_instructions(owner_id: str | List[str], max_chars: int = 14000) -> str:
    """Gom nội dung các file Agent / Skill đang bật của user (cắt gọn an toàn tránh tràn context window)."""
    agents = await db_list_user_agents(owner_id, include_content=True)
    active = [a for a in agents if a.get("enabled") and (a.get("content") or "").strip()]
    if not active:
        return ""
    per_file_budget = max(2500, max_chars // len(active))
    blocks = []
    total = 0
    for a in active:
        snippet = (a["content"] or "").strip()[:per_file_budget]
        block = f"[AGENT / SKILL: {a['name']}]\n{snippet}"
        if total + len(block) > max_chars:
            remaining = max_chars - total
            if remaining > 200:
                blocks.append(block[:remaining])
            break
        blocks.append(block)
        total += len(block)
    return "\n\n".join(blocks)
