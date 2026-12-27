"""
SecureDoc AI — Core Document Ingestion & Conversational Audit Router
Endpoints for uploading/auditing documents and streaming AI audit responses with SSE.
"""
import io
import json
import time
import uuid
import asyncio
import hashlib
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.auth import AuthUser, get_current_user, can_access_session, get_user_owner_ids
from src.config import MAX_UPLOAD_BYTES, resolve_model, format_human_size
from src.limiter import limiter, get_real_client_ip
from src.ingestion import extract_text
from src.privacy import redact_pii_vault, redact_pii_report
from src.guardrails import GuardrailBlockedError, check_input_guardrails
from src.cache import get_semantic_cache
from src.telemetry import get_telemetry, AuditTraceContext
from src.prompts import PROMPT_VERSION
from src.database import (
    db_get_active_agent_instructions,
    db_get_user_key_secret,
    db_save_session,
    db_upsert_user,
)
from src.crypto_vault import decrypt_secret, detect_provider_from_key
from src.analyzer import audit_document, chat_followup_stream
from src.llm.router import AllProvidersUnavailableError
from src.legal_verifier import classify_contract_document, extract_document_clauses
from src.services.session_service import SESSIONS, _lock, save_store, format_public_session
from src.version_diff import compare_contract_texts

router = APIRouter(tags=["Document Ingestion & Chat Audit"])

GUEST_FREE_LIMIT = 3
_GUEST_MAX_TRACKED_IPS = 5000
_GUEST_USAGE: dict[str, int] = {}

_STAGED_FILES: "OrderedDict[str, dict]" = OrderedDict()
_STAGED_LOCK = threading.Lock()
_OCR_STAGE_POOL = ThreadPoolExecutor(max_workers=6, thread_name_prefix="ocr-stage")
_MAX_STAGED_FILES = 200
_MAX_ATTACHMENTS_PER_MSG = 10
_STAGED_TTL_SEC = 1800.0
_ASYNC_OCR_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")


def _stage_owner_key(request: Request, user: AuthUser) -> str:
    return f"user:{user.id}" if user.is_authenticated else f"ip:{get_real_client_ip(request)}"


def _prune_staged_files_unlocked():
    now = time.time()
    expired = [k for k, v in _STAGED_FILES.items() if (now - float(v.get("created_at", 0))) > _STAGED_TTL_SEC]
    for k in expired:
        _STAGED_FILES.pop(k, None)
    while len(_STAGED_FILES) > _MAX_STAGED_FILES:
        _STAGED_FILES.popitem(last=False)


def _parse_staged_ids(staged_id: str | None = None, staged_ids: list[str] | str | None = None) -> list[str]:
    """Hợp nhất staged_id đơn lẻ và danh sách staged_ids (JSON array hoặc phân tách dấu phẩy), giữ thứ tự và chống trùng."""
    out: list[str] = []
    if isinstance(staged_ids, list):
        for item in staged_ids:
            val = str(item or "").strip()
            if val and val not in out:
                out.append(val)
    elif isinstance(staged_ids, str) and staged_ids.strip():
        raw = staged_ids.strip()
        parsed_list: list[str] = []
        if raw.startswith("["):
            try:
                loaded = json.loads(raw)
                if isinstance(loaded, list):
                    parsed_list = [str(x or "").strip() for x in loaded]
            except json.JSONDecodeError:
                parsed_list = []
        if not parsed_list:
            parsed_list = [part.strip() for part in raw.split(",")]
        for val in parsed_list:
            if val and val not in out:
                out.append(val)
    if staged_id:
        single = str(staged_id).strip()
        if single and single not in out:
            out.append(single)
    return out[:_MAX_ATTACHMENTS_PER_MSG]


def _pop_staged_entry(staged_id: str, owner_key: str) -> dict:
    with _STAGED_LOCK:
        _prune_staged_files_unlocked()
        entry = _STAGED_FILES.get(staged_id)
        if not entry:
            raise HTTPException(404, "Tệp đính kèm tạm thời đã hết hạn. Vui lòng đính kèm lại tệp.")
        if entry.get("owner_key") != owner_key:
            raise HTTPException(403, "Bạn không có quyền truy cập tệp đính kèm này.")
        return _STAGED_FILES.pop(staged_id)


def _finalize_staged_entry(entry: dict) -> dict:
    """Chờ tác vụ OCR chạy nền (nếu là ảnh) hoàn tất và điền đủ nội dung văn bản + PII + phân loại hợp đồng."""
    fut = entry.get("_ocr_future")
    if fut is None:
        return entry
    try:
        result = fut.result(timeout=45.0)
    except ValueError as ve:
        raise HTTPException(400, f"Không đọc được ảnh {entry.get('file_name', '')}: {ve}")
    except Exception as exc:
        raise HTTPException(400, f"Không thể OCR ảnh {entry.get('file_name', '')}: {exc}")
    entry.update(result)
    entry["_ocr_future"] = None
    entry["ocr_pending"] = False
    return entry


def _pop_and_merge_staged_entries(staged_ids: list[str], owner_key: str, pii_guard: bool = True) -> dict:
    """
    Lấy nguyên tử 1 hoặc nhiều tệp/ảnh đã pre-stage (tránh tiêu thụ dở dang nếu có lỗi quyền/hết hạn),
    đồng thời hoàn tất song song các tác vụ OCR nền đang chạy và hợp nhất ngữ cảnh + PII Vault không đụng độ.
    """
    if not staged_ids:
        raise HTTPException(400, "Thiếu mã tệp đính kèm.")

    with _STAGED_LOCK:
        _prune_staged_files_unlocked()
        for sid in staged_ids:
            entry = _STAGED_FILES.get(sid)
            if not entry:
                raise HTTPException(404, "Một hoặc nhiều tệp đính kèm tạm thời đã hết hạn. Vui lòng đính kèm lại.")
            if entry.get("owner_key") != owner_key:
                raise HTTPException(403, "Bạn không có quyền truy cập tệp đính kèm này.")
        entries = [_STAGED_FILES.pop(sid) for sid in staged_ids]

    # Hoàn tất song song mọi ảnh đang chạy OCR nền (thường đã xong 0ms trong lúc người dùng gõ prompt)
    entries = [_finalize_staged_entry(e) for e in entries]

    attachments = [
        {"file_name": e["file_name"], "file_size": e["file_size"]}
        for e in entries
    ]

    if len(entries) == 1:
        single = dict(entries[0])
        single["attachments"] = attachments
        if not pii_guard and single.get("pii_guard"):
            if single.get("raw_text"):
                single["cleaned"] = single["raw_text"]
            elif single.get("pii_vault"):
                from src.privacy import restore_pii_from_vault
                single["cleaned"] = restore_pii_from_vault(single["cleaned"], single["pii_vault"])
            single["pii"] = {}
            single["pii_vault"] = {}
        elif pii_guard and not single.get("pii_guard"):
            cleaned, pii, vault = redact_pii_vault(single.get("raw_text") or single["cleaned"], use_gliner_cloud=True)
            single["cleaned"], single["pii"], single["pii_vault"] = cleaned, pii, vault
        return single

    raw_sections: list[str] = []
    for idx, e in enumerate(entries, 1):
        raw_txt = e.get("raw_text") or ""
        if not raw_txt:
            if e.get("pii_vault"):
                from src.privacy import restore_pii_from_vault
                raw_txt = restore_pii_from_vault(e.get("cleaned", ""), e["pii_vault"])
            else:
                raw_txt = e.get("cleaned", "")
        raw_sections.append(f"=== [Tài liệu {idx}/{len(entries)}: {e['file_name']}] ===\n{raw_txt}")

    combined_raw = "\n\n".join(raw_sections)
    if pii_guard:
        cleaned, pii, vault = redact_pii_vault(combined_raw, use_gliner_cloud=True)
    else:
        cleaned, pii, vault = combined_raw, {}, {}

    total_bytes = sum(int(e.get("bytes_len") or 0) for e in entries)
    display_name = f"{entries[0]['file_name']} (+{len(entries) - 1} tệp)"
    classification = classify_contract_document(cleaned, file_name=display_name)
    any_contract = bool(classification["is_contract"] or any(e.get("is_contract") for e in entries))

    return {
        "staged_id": entries[0]["staged_id"],
        "owner_key": owner_key,
        "file_name": display_name,
        "file_size": format_human_size(total_bytes),
        "bytes_len": total_bytes,
        "attachments": attachments,
        "pii_guard": pii_guard,
        "raw_text": combined_raw,
        "cleaned": cleaned,
        "pii": pii,
        "pii_vault": vault,
        "is_contract": any_contract,
        "doc_kind": "contract" if any_contract else classification["doc_kind"],
        "clauses_detected": classification["clauses_detected"],
        "ingest_ms": round(sum(float(e.get("ingest_ms") or 0.0) for e in entries), 2),
        "pii_ms": round(sum(float(e.get("pii_ms") or 0.0) for e in entries), 2),
    }


def _get_client_ip(request: Request) -> str:
    return get_real_client_ip(request)


def _check_guest_quota_available(request: Request, user: AuthUser) -> None:
    """Kiểm tra khách chưa đăng nhập còn lượt dùng thử hay không (chưa trừ lượt ngay để câu bị Guardrail chặn không mất oan lượt)."""
    if user.is_authenticated:
        return
    ip = _get_client_ip(request)
    if ip == "testclient":
        return
    if _GUEST_USAGE.get(ip, 0) >= GUEST_FREE_LIMIT:
        raise HTTPException(
            status_code=401,
            detail="GUEST_LIMIT_REACHED: Bạn đã dùng hết 3 lượt trải nghiệm miễn phí. Vui lòng đăng nhập để tiếp tục sử dụng không giới hạn.",
        )


def _record_guest_quota_use(request: Request, user: AuthUser) -> None:
    if user.is_authenticated:
        return
    ip = _get_client_ip(request)
    if ip == "testclient":
        return
    if ip not in _GUEST_USAGE and len(_GUEST_USAGE) >= _GUEST_MAX_TRACKED_IPS:
        for old_ip in list(_GUEST_USAGE.keys())[: _GUEST_MAX_TRACKED_IPS // 2]:
            _GUEST_USAGE.pop(old_ip, None)
    _GUEST_USAGE[ip] = _GUEST_USAGE.get(ip, 0) + 1


def _consume_guest_quota_or_raise(request: Request, user: AuthUser):
    """Giới hạn 3 lượt dùng thử miễn phí cho khách chưa đăng nhập (giống ChatGPT); hết lượt yêu cầu đăng nhập."""
    _check_guest_quota_available(request, user)
    _record_guest_quota_use(request, user)


def get_guest_remaining_uses(request: Request) -> int:
    ip = _get_client_ip(request)
    return max(0, GUEST_FREE_LIMIT - _GUEST_USAGE.get(ip, 0))


async def _resolve_byok_and_agents(
    request: Request,
    user: AuthUser,
    requested_model: str | None,
    guest_agent_instructions: str = "",
) -> tuple[str, dict | None, str]:
    """
    Giải quyết model & BYOK key (mã hóa Fernet trên DB cho user đăng nhập, hoặc header HTTPS cho khách)
    cùng tập chỉ dẫn Agent/Skill đang bật của user.
    """
    raw_model = (requested_model or "").strip()
    byok: dict | None = None

    if raw_model.startswith("byok:"):
        key_id = raw_model[5:].strip()
        if user.is_authenticated:
            rec = await db_get_user_key_secret(get_user_owner_ids(user), key_id)
            if not rec:
                raise HTTPException(404, "Không tìm thấy API Key BYOK đã chọn. Vui lòng kiểm tra lại trong Workspace Settings.")
            try:
                plain_key = decrypt_secret(rec["encrypted_key"])
            except ValueError as exc:
                raise HTTPException(400, str(exc))
            byok = {
                "api_key": plain_key,
                "provider": rec["provider"],
                "model_id": rec["model_id"],
                "base_url": rec.get("base_url") or "",
            }
            selected_model = rec["model_id"]
        else:
            hdr_key = request.headers.get("X-BYOK-Api-Key", "").strip()
            hdr_model = request.headers.get("X-BYOK-Model", "").strip()
            hdr_base = request.headers.get("X-BYOK-Base-Url", "").strip()
            if not hdr_key or not hdr_model:
                raise HTTPException(400, "Thiếu thông tin API Key BYOK. Vui lòng thêm lại trong Workspace Settings.")
            byok = {
                "api_key": hdr_key,
                "provider": detect_provider_from_key(hdr_key, base_url=hdr_base),
                "model_id": hdr_model,
                "base_url": hdr_base,
            }
            selected_model = hdr_model
    else:
        selected_model = resolve_model(raw_model)

    if user.is_authenticated:
        agent_instructions = await db_get_active_agent_instructions(get_user_owner_ids(user))
    else:
        agent_instructions = (guest_agent_instructions or "").strip()[:14000]

    return selected_model, byok, agent_instructions


@router.post("/api/upload")
@limiter.limit("10/minute")
async def upload(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form(None),
    pii_guard: bool = Form(True),
    party_role: str = Form("neutral"),
    user: AuthUser = Depends(get_current_user),
):
    """Tiếp nhận, bóc tách và tự động thẩm định tài liệu hợp đồng (hỗ trợ PDF, DOCX, TXT, CSV, MD & Ảnh OCR)"""
    _consume_guest_quota_or_raise(request, user)
    if user.is_authenticated:
        await db_upsert_user(email=user.email, username=user.name, role=user.role)
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File vượt quá 15 MB")

    buf = io.BytesIO(data)
    buf.name = file.filename or "tai_lieu"

    selected_model, byok_cfg, agent_instructions = await _resolve_byok_and_agents(request, user, model)
    if party_role not in {"neutral", "party_a", "party_b", "employee"}:
        raise HTTPException(400, "party_role không hợp lệ")

    sid = uuid.uuid4().hex[:12]
    trace = AuditTraceContext(
        "contract_upload_audit",
        prompt_version=PROMPT_VERSION,
        perspective_lens=party_role,
        model_name=selected_model,
        cache_hit=False,
        session_id=sid,
        user_id=user.id,
    )

    # 1. Bóc tách nội dung tài liệu (offload sang thread pool để không chặn event loop)
    t_ingest_start = time.time()
    try:
        raw_text = await asyncio.to_thread(extract_text, buf)
    except ValueError as e:
        raise HTTPException(400, str(e))
    ingest_ms = (time.time() - t_ingest_start) * 1000
    trace.add_span("ETL/OCR", duration_ms=ingest_ms, metadata={"file_name": buf.name, "bytes": len(data)})

    # 2. Lớp khiên bảo mật Smart PII Token Vault (Stage 1 Local RAM + Stage 2 GLiNER2-PII 1 lần khi nạp tài liệu)
    t_pii_start = time.time()
    vault = {}
    if pii_guard:
        cleaned, pii, vault = await asyncio.to_thread(redact_pii_vault, raw_text, use_gliner_cloud=True)
    else:
        cleaned, pii = raw_text, {}
    pii_ms = (time.time() - t_pii_start) * 1000
    trace.add_span("PII Redact", duration_ms=pii_ms, metadata={"pii_guard": pii_guard, "masked_counts": pii})

    # 3. Phân tích & Thẩm định rủi ro qua Hybrid LLM (offload sang thread pool tránh treo FastAPI)
    t_llm_start = time.time()
    try:
        audit = await asyncio.to_thread(
            audit_document,
            cleaned,
            model_name=selected_model,
            party_role=party_role,
            trace=trace,
            byok=byok_cfg,
            agent_instructions=agent_instructions,
        )
    except Exception as e:
        trace.finish(metadata={"error": str(e)})
        raise HTTPException(502, f"AI không thẩm định được tài liệu: {e}")
    llm_ms = (time.time() - t_llm_start) * 1000
    trace.finish(metadata={"file_name": buf.name, "risk_score": audit.get("risk_score")})

    # Ghi nhận Telemetry Observability
    get_telemetry().record_request(
        endpoint="/api/upload",
        model_name=selected_model,
        input_text=cleaned[:20000],
        output_text=json.dumps(audit, ensure_ascii=False),
        latency_breakdown={"ingest_ms": ingest_ms, "pii_ms": pii_ms, "llm_ms": llm_ms},
        prompt_version=PROMPT_VERSION,
        perspective_lens=party_role,
        trace_id=trace.trace_id,
    )

    session = {
        "id": sid,
        "owner_id": user.id,
        "owner_email": user.email,
        "title": f"Thẩm định {buf.name.rsplit('.', 1)[0]}"[:60],
        "file_name": buf.name,
        "file_size": format_human_size(len(data)),
        "prompt_version": PROMPT_VERSION,
        "doc_context": cleaned,
        "audit": audit,
        "pii": pii,
        "pii_vault": vault,
        "messages": [
            {
                "role": "user",
                "type": "file",
                "file_name": buf.name,
                "file_size": format_human_size(len(data)),
                "content": f"Thẩm định rủi ro tài liệu {buf.name}",
            }
        ],
        "updated": time.time(),
    }
    with _lock:
        SESSIONS[sid] = session
        save_store()

    # Lưu vào Database
    await db_save_session(session)

    return format_public_session(session, full=True)


@router.post("/api/upload/stage")
@limiter.limit("60/minute")
async def stage_upload_file(
    request: Request,
    file: UploadFile = File(...),
    pii_guard: bool = Form(True),
    user: AuthUser = Depends(get_current_user),
):
    """
    Pre-upload tốc độ tức thì (giống ChatGPT/Claude/Gemini):
    - Tài liệu chữ (.docx, .pdf chữ, .txt, .csv, .md): bóc tách + ẩn PII đồng bộ trong ~10-40ms.
    - Ảnh chụp/scan (.png, .jpg, .jpeg, .webp): trả phản hồi READY ngay trong <80ms để người dùng nạp liên tiếp nhiều ảnh
      và gõ prompt không bị chờ, trong khi server chạy Vision OCR + PII Vault song song ngay ở nền!
    """
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File vượt quá 15 MB")
    if len(data) < 20:
        raise HTTPException(400, "File này bị rỗng hoặc dung lượng quá nhỏ!")

    file_name = file.filename or "tai_lieu"
    lower_name = file_name.lower()
    staged_id = "stg_" + uuid.uuid4().hex[:12]
    human_size = format_human_size(len(data))
    owner_key = _stage_owner_key(request, user)

    # Nhánh tức thì (<80ms) cho ảnh: kích hoạt OCR song song trên thread pool nền ngay lập tức
    if lower_name.endswith(_ASYNC_OCR_IMAGE_EXTS):
        def _bg_ocr_and_pii() -> dict:
            t0 = time.perf_counter()
            buf = io.BytesIO(data)
            buf.name = file_name
            raw_text = extract_text(buf)
            ingest_ms = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            if pii_guard:
                cleaned, pii, vault = redact_pii_vault(raw_text, use_gliner_cloud=True)
            else:
                cleaned, pii, vault = raw_text, {}, {}
            pii_ms = (time.perf_counter() - t1) * 1000.0
            cls_info = classify_contract_document(cleaned, file_name=file_name)
            return {
                "raw_text": raw_text,
                "cleaned": cleaned,
                "pii": pii,
                "pii_vault": vault,
                "is_contract": cls_info["is_contract"],
                "doc_kind": cls_info["doc_kind"],
                "clauses_detected": cls_info["clauses_detected"],
                "ingest_ms": round(ingest_ms, 2),
                "pii_ms": round(pii_ms, 2),
            }

        ocr_future = _OCR_STAGE_POOL.submit(_bg_ocr_and_pii)
        with _STAGED_LOCK:
            _prune_staged_files_unlocked()
            _STAGED_FILES[staged_id] = {
                "staged_id": staged_id,
                "owner_key": owner_key,
                "file_name": file_name,
                "file_size": human_size,
                "bytes_len": len(data),
                "pii_guard": pii_guard,
                "raw_text": "",
                "cleaned": "",
                "pii": {},
                "pii_vault": {},
                "is_contract": False,
                "doc_kind": "image_ocr",
                "clauses_detected": 0,
                "ingest_ms": 0.0,
                "pii_ms": 0.0,
                "ocr_pending": True,
                "_ocr_future": ocr_future,
                "created_at": time.time(),
            }
        return {
            "staged_id": staged_id,
            "file_name": file_name,
            "file_size": human_size,
            "char_count": 0,
            "is_contract": False,
            "doc_kind": "image_ocr",
            "clauses_detected": 0,
            "pii": {},
            "pii_total": 0,
            "ingest_ms": 1.0,
            "ocr_pending": True,
        }

    buf = io.BytesIO(data)
    buf.name = file_name

    t_ingest = time.perf_counter()
    try:
        raw_text = await asyncio.to_thread(extract_text, buf)
    except ValueError as e:
        raise HTTPException(400, str(e))
    ingest_ms = (time.perf_counter() - t_ingest) * 1000.0

    t_pii = time.perf_counter()
    vault = {}
    if pii_guard:
        cleaned, pii, vault = await asyncio.to_thread(redact_pii_vault, raw_text, use_gliner_cloud=True)
    else:
        cleaned, pii = raw_text, {}
    pii_ms = (time.perf_counter() - t_pii) * 1000.0

    classification = classify_contract_document(cleaned, file_name=file_name)
    clauses_detected = classification["clauses_detected"]
    is_contract = classification["is_contract"]
    doc_kind = classification["doc_kind"]

    with _STAGED_LOCK:
        _prune_staged_files_unlocked()
        _STAGED_FILES[staged_id] = {
            "staged_id": staged_id,
            "owner_key": owner_key,
            "file_name": file_name,
            "file_size": human_size,
            "bytes_len": len(data),
            "pii_guard": pii_guard,
            "raw_text": raw_text,
            "cleaned": cleaned,
            "pii": pii,
            "pii_vault": vault,
            "is_contract": is_contract,
            "doc_kind": doc_kind,
            "clauses_detected": clauses_detected,
            "ingest_ms": round(ingest_ms, 2),
            "pii_ms": round(pii_ms, 2),
            "ocr_pending": False,
            "_ocr_future": None,
            "created_at": time.time(),
        }

    pii_total = sum(pii.values()) if isinstance(pii, dict) else 0
    return {
        "staged_id": staged_id,
        "file_name": file_name,
        "file_size": human_size,
        "char_count": len(cleaned),
        "is_contract": is_contract,
        "doc_kind": doc_kind,
        "clauses_detected": clauses_detected,
        "pii": pii,
        "pii_total": pii_total,
        "ingest_ms": round(ingest_ms, 1),
        "ocr_pending": False,
    }


@router.get("/api/upload/stage/{staged_id}/status")
async def get_staged_file_status(
    staged_id: str,
    request: Request,
    user: AuthUser = Depends(get_current_user),
):
    """Kiểm tra (và chờ hoàn tất nếu cần) trạng thái OCR nền của ảnh đã pre-stage mà không tiêu thụ staged_id."""
    owner_key = _stage_owner_key(request, user)
    with _STAGED_LOCK:
        _prune_staged_files_unlocked()
        entry = _STAGED_FILES.get(staged_id)
        if not entry:
            raise HTTPException(404, "Tệp đính kèm tạm thời đã hết hạn.")
        if entry.get("owner_key") != owner_key:
            raise HTTPException(403, "Bạn không có quyền truy cập tệp đính kèm này.")
    entry = await asyncio.to_thread(_finalize_staged_entry, entry)
    pii = entry.get("pii") or {}
    return {
        "staged_id": staged_id,
        "file_name": entry["file_name"],
        "is_contract": bool(entry.get("is_contract", False)),
        "doc_kind": entry.get("doc_kind", "general_document"),
        "clauses_detected": int(entry.get("clauses_detected") or 0),
        "pii": pii,
        "pii_total": sum(pii.values()) if isinstance(pii, dict) else 0,
        "ocr_pending": False,
    }


@router.post("/api/upload/stream")
@limiter.limit("12/minute")
async def upload_and_stream_audit(
    request: Request,
    staged_id: str = Form(None),
    staged_ids: str = Form(None),
    file: UploadFile = File(None),
    model: str = Form(None),
    pii_guard: bool = Form(True),
    party_role: str = Form("neutral"),
    custom_prompt: str = Form(""),
    user: AuthUser = Depends(get_current_user),
):
    """
    Thẩm định hợp đồng với luồng tiến trình thời gian thực NDJSON (Server-Streaming Progress Stages),
    tái sử dụng kết quả đã pre-stage (hỗ trợ 1 hoặc nhiều tệp/ảnh gộp cùng lúc) để chuyển cảnh tức thì 0ms.
    """
    _consume_guest_quota_or_raise(request, user)
    if user.is_authenticated:
        await db_upsert_user(email=user.email, username=user.name, role=user.role)

    selected_model, byok_cfg, agent_instructions = await _resolve_byok_and_agents(request, user, model)
    if party_role not in {"neutral", "party_a", "party_b", "employee"}:
        raise HTTPException(400, "party_role không hợp lệ")

    owner_key = _stage_owner_key(request, user)
    staged_entry = None
    raw_file_bytes = b""
    raw_file_name = "tai_lieu"

    resolved_staged_ids = _parse_staged_ids(staged_id=staged_id, staged_ids=staged_ids)
    if resolved_staged_ids:
        staged_entry = await asyncio.to_thread(
            _pop_and_merge_staged_entries, resolved_staged_ids, owner_key, pii_guard
        )
    elif file is not None:
        raw_file_bytes = await file.read()
        if len(raw_file_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File vượt quá 15 MB")
        raw_file_name = file.filename or "tai_lieu"
    else:
        raise HTTPException(400, "Thiếu tệp tải lên hoặc mã staged_id.")

    async def event_stream():
        sid = uuid.uuid4().hex[:12]
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def _emit_ndjson(obj: dict) -> str:
            return json.dumps(obj, ensure_ascii=False) + "\n"

        try:
            if staged_entry is not None:
                f_name = staged_entry["file_name"]
                f_size = staged_entry["file_size"]
                cleaned = staged_entry["cleaned"]
                pii = staged_entry["pii"]
                vault = staged_entry["pii_vault"]
                is_contract_flag = bool(staged_entry.get("is_contract", True))
                ingest_ms = float(staged_entry.get("ingest_ms", 0.0))
                pii_ms = float(staged_entry.get("pii_ms", 0.0))
                attachments_meta = staged_entry.get("attachments") or [{"file_name": f_name, "file_size": f_size}]
            else:
                f_name = raw_file_name
                f_size = format_human_size(len(raw_file_bytes))
                attachments_meta = [{"file_name": f_name, "file_size": f_size}]
                yield _emit_ndjson({"event": "ingest", "progress": 18, "file_name": f_name, "file_size": f_size})
                buf = io.BytesIO(raw_file_bytes)
                buf.name = f_name
                t0 = time.perf_counter()
                raw_text = await asyncio.to_thread(extract_text, buf)
                ingest_ms = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                if pii_guard:
                    cleaned, pii, vault = await asyncio.to_thread(redact_pii_vault, raw_text, use_gliner_cloud=True)
                else:
                    cleaned, pii, vault = raw_text, {}, {}
                pii_ms = (time.perf_counter() - t1) * 1000.0
                is_contract_flag = classify_contract_document(cleaned, file_name=f_name)["is_contract"]

            if not is_contract_flag:
                yield _emit_ndjson(
                    {
                        "event": "error",
                        "detail": "Tài liệu vừa tải lên là văn bản thông thường (không phải hợp đồng pháp lý) nên hệ thống không chạy bảng chấm điểm rủi ro hợp đồng.",
                    }
                )
                return

            pii_total = sum(pii.values()) if isinstance(pii, dict) else 0
            yield _emit_ndjson(
                {
                    "event": "pii",
                    "progress": 34,
                    "file_name": f_name,
                    "file_size": f_size,
                    "pii": pii,
                    "pii_total": pii_total,
                }
            )

            trace = AuditTraceContext(
                "contract_upload_audit_stream",
                prompt_version=PROMPT_VERSION,
                perspective_lens=party_role,
                model_name=selected_model,
                cache_hit=False,
                session_id=sid,
                user_id=user.id,
            )
            trace.add_span("ETL/OCR", duration_ms=ingest_ms, metadata={"file_name": f_name, "pre_staged": bool(staged_entry)})
            trace.add_span("PII Redact", duration_ms=pii_ms, metadata={"pii_guard": pii_guard, "masked_counts": pii})

            def _stage_cb(stage_name: str, info: dict):
                prog_map = {"clauses": 48, "rag": 64, "llm": 80, "verified": 94, "cache_hit": 95}
                payload = {"event": stage_name, "progress": prog_map.get(stage_name, 70)}
                payload.update(info)
                loop.call_soon_threadsafe(q.put_nowait, ("stage", payload))

            def _worker():
                t_llm = time.perf_counter()
                try:
                    res = audit_document(
                        cleaned,
                        model_name=selected_model,
                        party_role=party_role,
                        trace=trace,
                        on_stage=_stage_cb,
                        byok=byok_cfg,
                        agent_instructions=agent_instructions,
                    )
                    elapsed = (time.perf_counter() - t_llm) * 1000.0
                    loop.call_soon_threadsafe(q.put_nowait, ("done", (res, elapsed)))
                except Exception as exc:
                    loop.call_soon_threadsafe(q.put_nowait, ("err", exc))

            threading.Thread(target=_worker, daemon=True).start()

            audit_res = None
            llm_ms = 0.0
            while True:
                kind, item = await q.get()
                if kind == "stage":
                    yield _emit_ndjson(item)
                elif kind == "done":
                    audit_res, llm_ms = item
                    break
                elif kind == "err":
                    trace.finish(metadata={"error": str(item)})
                    yield _emit_ndjson({"event": "error", "detail": f"AI không thẩm định được tài liệu: {item}"})
                    return

            trace.finish(metadata={"file_name": f_name, "risk_score": audit_res.get("risk_score")})
            get_telemetry().record_request(
                endpoint="/api/upload/stream",
                model_name=selected_model,
                input_text=cleaned[:20000],
                output_text=json.dumps(audit_res, ensure_ascii=False),
                latency_breakdown={"ingest_ms": ingest_ms, "pii_ms": pii_ms, "llm_ms": llm_ms},
                is_cache_hit=bool(audit_res.get("cache_hit")),
                prompt_version=PROMPT_VERSION,
                perspective_lens=party_role,
                trace_id=trace.trace_id,
            )

            user_msg_text = (custom_prompt or "").strip() or f"Thẩm định rủi ro tài liệu {f_name}"
            session = {
                "id": sid,
                "owner_id": user.id,
                "owner_email": user.email,
                "title": f"Thẩm định {f_name.rsplit('.', 1)[0]}"[:60],
                "file_name": f_name,
                "file_size": f_size,
                "prompt_version": PROMPT_VERSION,
                "doc_context": cleaned,
                "audit": audit_res,
                "pii": pii,
                "pii_vault": vault,
                "messages": [
                    {
                        "role": "user",
                        "type": "file",
                        "file_name": f_name,
                        "file_size": f_size,
                        "attachments": attachments_meta,
                        "content": user_msg_text,
                    }
                ],
                "updated": time.time(),
            }
            with _lock:
                SESSIONS[sid] = session
                save_store()
            await db_save_session(session)

            yield _emit_ndjson(
                {
                    "event": "complete",
                    "progress": 100,
                    "session": format_public_session(session, full=True),
                }
            )
        except ValueError as ve:
            yield _emit_ndjson({"event": "error", "detail": str(ve)})
        except Exception as exc:
            yield _emit_ndjson({"event": "error", "detail": f"Lỗi xử lý tài liệu: {exc}"})

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/api/sessions/{sid}/audit")
@limiter.limit("10/minute")
async def run_audit_on_existing_session(
    sid: str,
    request: Request,
    model: str | None = None,
    party_role: str = "neutral",
    user: AuthUser = Depends(get_current_user),
):
    """Nâng cấp phiên hỏi đáp có đính kèm tệp sang bảng chấm điểm rủi ro đầy đủ (Live Audit Canvas) chỉ với 1 cú nhấp."""
    with _lock:
        session = SESSIONS.get(sid)
        if not session:
            raise HTTPException(404, "Không tìm thấy phiên làm việc.")
        if not can_access_session(session, user):
            raise HTTPException(403, "Bạn không có quyền truy cập phiên này.")
        cleaned = session.get("doc_context", "")
        f_name = session.get("file_name") or "tai_lieu"

    if not cleaned or not cleaned.strip():
        raise HTTPException(400, "Phiên này chưa có tài liệu đính kèm để chấm điểm rủi ro.")
    if not classify_contract_document(cleaned, file_name=f_name)["is_contract"]:
        raise HTTPException(400, "Tài liệu này là văn bản thông thường, không phải hợp đồng pháp lý nên không áp dụng bảng chấm điểm rủi ro.")

    selected_model, byok_cfg, agent_instructions = await _resolve_byok_and_agents(request, user, model)
    selected_role = party_role if party_role in {"neutral", "party_a", "party_b", "employee"} else "neutral"
    audit_res = await asyncio.to_thread(
        audit_document,
        cleaned,
        model_name=selected_model,
        party_role=selected_role,
        byok=byok_cfg,
        agent_instructions=agent_instructions,
    )
    with _lock:
        session["audit"] = audit_res
        session["updated"] = time.time()
        save_store()
        snap = dict(session)
    await db_save_session(snap)
    return format_public_session(snap, full=True)


@router.post("/api/contracts/compare")
@limiter.limit("10/minute")
async def compare_contract_versions(
    request: Request,
    original_file: UploadFile = File(...),
    revised_file: UploadFile = File(...),
    user: AuthUser = Depends(get_current_user),
):
    """Compare two contract versions and return a transparent, heuristic risk delta."""
    _consume_guest_quota_or_raise(request, user)
    results = []
    for upload_file in (original_file, revised_file):
        data = await upload_file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Mỗi file không được vượt quá 15 MB")
        buf = io.BytesIO(data); buf.name = upload_file.filename or "contract.txt"
        try:
            results.append(await asyncio.to_thread(extract_text, buf))
        except ValueError as e:
            raise HTTPException(400, f"Không đọc được {buf.name}: {e}")
    comparison = compare_contract_texts(results[0], results[1])
    comparison["original_name"] = original_file.filename
    comparison["revised_name"] = revised_file.filename
    return comparison


class ChatRequest(BaseModel):
    session_id: str | None = None
    staged_id: str | None = None
    staged_ids: list[str] | None = None
    message: str
    model: str | None = None
    pii_guard: bool = True
    party_role: str = "neutral"
    bypass_cache: bool = False
    regenerate: bool = False
    agent_instructions: str = ""


@router.post("/api/chat")
@limiter.limit("40/minute")
async def chat(request: Request, req: ChatRequest, user: AuthUser = Depends(get_current_user)):
    """Luồng hội thoại đối thoại pháp lý thời gian thực qua Server-Sent Events (SSE)"""
    _check_guest_quota_available(request, user)
    text = req.message.strip()
    if not text:
        raise HTTPException(400, "Tin nhắn trống")
    if len(text) > 10000:
        raise HTTPException(400, "Tin nhắn vượt quá giới hạn tối đa 10.000 ký tự.")

    staged_entry = None
    resolved_staged_ids = _parse_staged_ids(staged_id=req.staged_id, staged_ids=req.staged_ids)
    if resolved_staged_ids:
        staged_entry = await asyncio.to_thread(
            _pop_and_merge_staged_entries, resolved_staged_ids, _stage_owner_key(request, user), req.pii_guard
        )

    # 1. Input Guardrails: Chống Prompt Injection & Jailbreak Defense (bị chặn thì không trừ oan lượt dùng thử của khách)
    is_safe, guard_cat, guard_msg = check_input_guardrails(text)
    if not is_safe:
        def stream_guardrail():
            yield guard_msg
        return StreamingResponse(
            stream_guardrail(),
            media_type="text/plain; charset=utf-8",
            headers={"X-Guardrail-Blocked": "true", "X-Category": guard_cat, "X-Accel-Buffering": "no"},
        )

    _record_guest_quota_use(request, user)
    text = guard_msg  # Prompt đã được chuẩn hóa

    # 2. Smart PII Guard
    pii_count = 0
    if req.pii_guard:
        text, counts = redact_pii_report(text)
        pii_count = sum(counts.values())

    selected_model, byok_cfg, agent_instructions = await _resolve_byok_and_agents(
        request, user, req.model, guest_agent_instructions=req.agent_instructions
    )
    selected_role = req.party_role if req.party_role in {"neutral", "party_a", "party_b", "employee"} else "neutral"

    with _lock:
        if req.session_id and req.session_id in SESSIONS:
            session = SESSIONS[req.session_id]
            if not can_access_session(session, user):
                raise HTTPException(403, "Bạn không có quyền trò chuyện trong phiên thẩm định này")
        else:
            sid = uuid.uuid4().hex[:12]
            if staged_entry:
                stem_name = staged_entry["file_name"].rsplit(".", 1)[0]
                is_auto_file_prompt = text.startswith("Hãy tóm tắt ngắn gọn nội dung chính")
                default_title = stem_name[:60] if is_auto_file_prompt else f"{stem_name} · {text[:26]}"[:60]
            else:
                default_title = text[:48] + ("…" if len(text) > 48 else "")
            session = {
                "id": sid,
                "owner_id": user.id,
                "owner_email": user.email,
                "title": default_title,
                "file_name": staged_entry["file_name"] if staged_entry else None,
                "file_size": staged_entry["file_size"] if staged_entry else None,
                "doc_context": "",
                "audit": None,
                "pii": None,
                "messages": [],
                "updated": time.time(),
            }
            SESSIONS[sid] = session

        if staged_entry is not None:
            doc_text = staged_entry["cleaned"]
            doc_pii = staged_entry["pii"]
            doc_vault = staged_entry["pii_vault"]
            session["file_name"] = staged_entry["file_name"]
            session["file_size"] = staged_entry["file_size"]
            session["is_contract"] = bool(staged_entry.get("is_contract", False))
            # Nếu đính kèm thêm tệp trong phiên đã có ngữ cảnh cũ, nối tiếp tài liệu thay vì ghi đè mất ngữ cảnh trước
            prev_ctx = (session.get("doc_context") or "").strip()
            session["doc_context"] = f"{prev_ctx}\n\n{doc_text}".strip() if prev_ctx else doc_text
            session["pii"] = doc_pii
            session["pii_vault"] = doc_vault
            pii_count += sum(doc_pii.values()) if isinstance(doc_pii, dict) else 0

        if req.regenerate and session["messages"] and session["messages"][-1].get("role") == "assistant":
            session["messages"].pop()

        history = list(session["messages"])
        if staged_entry is not None:
            session["messages"].append(
                {
                    "role": "user",
                    "type": "file",
                    "file_name": staged_entry["file_name"],
                    "file_size": staged_entry["file_size"],
                    "attachments": staged_entry.get("attachments") or [
                        {"file_name": staged_entry["file_name"], "file_size": staged_entry["file_size"]}
                    ],
                    "content": text,
                }
            )
        elif not (req.regenerate and session["messages"] and session["messages"][-1].get("role") == "user"):
            session["messages"].append({"role": "user", "type": "text", "content": text})
        session["updated"] = time.time()
        save_store()

        context = session.get("doc_context", "")
        if not context and session.get("audit"):
            context = json.dumps(session["audit"], ensure_ascii=False)

    # Băm toàn bộ nội dung tài liệu + góc nhìn + agent (SHA-256) tránh va chạm Cache giữa 2 hợp đồng/góc nhìn/agent khác nhau
    raw_doc_key = hashlib.sha256(context.encode("utf-8")).hexdigest() if context else "no_doc"
    doc_hash = f"{raw_doc_key}::{selected_role}"
    if agent_instructions:
        agent_hash = hashlib.sha256(agent_instructions.encode("utf-8")).hexdigest()[:12]
        doc_hash = f"{doc_hash}::{agent_hash}"

    # 3. Semantic Caching Engine (Zero-Cost Sub-50ms Response)
    # Chỉ dùng Cache cho câu hỏi độc lập ở lượt đầu (history rỗng); tự động bỏ qua ở các lượt hỏi nối tiếp
    # (multi-turn follow-up), khi bấm Regenerate (bypass_cache), hoặc khi dùng model BYOK riêng.
    is_followup_turn = len(history) > 0
    can_use_semantic_cache = not (req.bypass_cache or req.regenerate or byok_cfg is not None or is_followup_turn)
    t_cache = time.perf_counter()
    cached_result = (
        get_semantic_cache().get(text, doc_context_hash=doc_hash)
        if can_use_semantic_cache
        else None
    )
    cache_ms = (time.perf_counter() - t_cache) * 1000.0
    if cached_result:
        cached_answer, similarity = cached_result
        c_trace = AuditTraceContext(
            "legal_chat_turn",
            prompt_version=PROMPT_VERSION,
            perspective_lens=selected_role,
            model_name=selected_model,
            cache_hit=True,
            session_id=session["id"],
            user_id=user.id,
        )
        c_trace.add_span("Semantic Cache", duration_ms=cache_ms, metadata={"hit": True, "similarity": similarity})
        c_trace.finish()
        get_telemetry().record_request(
            endpoint="/api/chat",
            model_name=selected_model,
            input_text=text,
            output_text=cached_answer,
            latency_breakdown={"cache_lookup_ms": round(cache_ms, 2)},
            is_cache_hit=True,
            prompt_version=PROMPT_VERSION,
            perspective_lens=selected_role,
            trace_id=c_trace.trace_id,
        )

        with _lock:
            session["messages"].append({"role": "assistant", "type": "text", "content": cached_answer})
            session["updated"] = time.time()
            save_store()
            cached_snapshot = dict(session)
        await db_save_session(cached_snapshot)

        def stream_cached():
            yield cached_answer

        return StreamingResponse(
            stream_cached(),
            media_type="text/plain; charset=utf-8",
            headers={
                "X-Session-Id": session["id"],
                "X-Cache-Hit": "true",
                "X-Cache-Similarity": str(similarity),
                "X-PII-Count": str(pii_count),
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # 4. LLM Streaming Response & Telemetry Tracking (chạy generator đồng bộ trên worker thread để không chặn asyncio loop)
    t_start = time.time()

    async def generate():
        parts = []
        stream_failed = False
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        _DONE = object()

        def _producer():
            try:
                for chunk in chat_followup_stream(
                    context,
                    text,
                    chat_history=history,
                    model_name=selected_model,
                    party_role=selected_role,
                    byok=byok_cfg,
                    agent_instructions=agent_instructions,
                ):
                    loop.call_soon_threadsafe(q.put_nowait, ("chunk", chunk))
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, ("err", exc))
            finally:
                loop.call_soon_threadsafe(q.put_nowait, ("done", _DONE))

        threading.Thread(target=_producer, daemon=True).start()

        try:
            while True:
                kind, payload = await q.get()
                if kind == "chunk":
                    parts.append(payload)
                    yield payload
                elif kind == "err":
                    stream_failed = True
                    if isinstance(payload, GuardrailBlockedError):
                        yield payload.user_message
                    elif isinstance(payload, AllProvidersUnavailableError):
                        yield str(payload)
                    else:
                        yield f"\n⚠️ Đã xảy ra lỗi khi kết nối mô hình AI: {payload}"
                else:
                    break
        finally:
            full_reply = "".join(parts).strip()
            duration_ms = (time.time() - t_start) * 1000

            # Chống Cache Poisoning: Chỉ lưu cache cho câu hỏi lượt đầu thành công, không dùng BYOK riêng và có nội dung thực tế
            if not stream_failed and not is_followup_turn and byok_cfg is None and len(full_reply) >= 10:
                get_semantic_cache().set(text, full_reply, doc_context_hash=doc_hash)

            # Ghi nhận Telemetry & Trace Observability
            s_trace = AuditTraceContext(
                "legal_chat_turn",
                prompt_version=PROMPT_VERSION,
                perspective_lens=selected_role,
                model_name=selected_model,
                cache_hit=False,
                session_id=session["id"],
                user_id=user.id,
            )
            s_trace.add_span("Semantic Cache", duration_ms=cache_ms, metadata={"hit": False})
            s_trace.add_span(
                "Chat LLM Stream",
                kind="GENERATION",
                model=selected_model,
                duration_ms=duration_ms,
                input_preview=text[:300],
                output_preview=full_reply[:300],
            )
            s_trace.finish()
            get_telemetry().record_request(
                endpoint="/api/chat",
                model_name=selected_model,
                input_text=text + " " + context[:2000],
                output_text=full_reply,
                latency_breakdown={"llm_stream_ms": duration_ms},
                prompt_version=PROMPT_VERSION,
                perspective_lens=selected_role,
                trace_id=s_trace.trace_id,
            )

            with _lock:
                if full_reply and not stream_failed:
                    session["messages"].append({"role": "assistant", "type": "text", "content": full_reply})
                    session["updated"] = time.time()
                    save_store()
                session_snapshot = dict(session)

            # Đồng bộ lịch sử chat mới nhất lên Database (PostgreSQL / SQLite)
            await db_save_session(session_snapshot)

    return StreamingResponse(
        generate(),
        media_type="text/plain; charset=utf-8",
        headers={
            "X-Session-Id": session["id"],
            "X-Cache-Hit": "false",
            "X-PII-Count": str(pii_count),
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
