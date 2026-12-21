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
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.auth import AuthUser, get_current_user, can_access_session
from src.config import MAX_UPLOAD_BYTES, resolve_model, format_human_size
from src.limiter import limiter, get_real_client_ip
from src.ingestion import extract_text
from src.privacy import redact_pii_vault, redact_pii_report
from src.guardrails import check_input_guardrails
from src.cache import get_semantic_cache
from src.telemetry import get_telemetry, AuditTraceContext
from src.prompts import PROMPT_VERSION
from src.database import db_save_session, db_upsert_user
from src.analyzer import audit_document, chat_followup_stream
from src.services.session_service import SESSIONS, _lock, save_store, format_public_session
from src.version_diff import compare_contract_texts

router = APIRouter(tags=["Document Ingestion & Chat Audit"])

GUEST_FREE_LIMIT = 3
_GUEST_MAX_TRACKED_IPS = 5000
_GUEST_USAGE: dict[str, int] = {}


def _get_client_ip(request: Request) -> str:
    return get_real_client_ip(request)


def _consume_guest_quota_or_raise(request: Request, user: AuthUser):
    """Giới hạn 3 lượt dùng thử miễn phí cho khách chưa đăng nhập (giống ChatGPT); hết lượt yêu cầu đăng nhập."""
    if user.is_authenticated:
        return
    ip = _get_client_ip(request)
    if ip == "testclient":
        return
    used = _GUEST_USAGE.get(ip, 0)
    if used >= GUEST_FREE_LIMIT:
        raise HTTPException(
            status_code=401,
            detail="GUEST_LIMIT_REACHED: Bạn đã dùng hết 3 lượt trải nghiệm miễn phí. Vui lòng đăng nhập để tiếp tục sử dụng không giới hạn.",
        )
    if ip not in _GUEST_USAGE and len(_GUEST_USAGE) >= _GUEST_MAX_TRACKED_IPS:
        for old_ip in list(_GUEST_USAGE.keys())[: _GUEST_MAX_TRACKED_IPS // 2]:
            _GUEST_USAGE.pop(old_ip, None)
    _GUEST_USAGE[ip] = used + 1


def get_guest_remaining_uses(request: Request) -> int:
    ip = _get_client_ip(request)
    return max(0, GUEST_FREE_LIMIT - _GUEST_USAGE.get(ip, 0))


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

    selected_model = resolve_model(model)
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

    # 2. Lớp khiên bảo mật Smart PII Token Vault
    t_pii_start = time.time()
    vault = {}
    if pii_guard:
        cleaned, pii, vault = redact_pii_vault(raw_text)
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
        "messages": [{"role": "user", "type": "file", "file_name": buf.name}],
        "updated": time.time(),
    }
    with _lock:
        SESSIONS[sid] = session
        save_store()

    # Lưu vào Database
    await db_save_session(session)

    return format_public_session(session, full=True)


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
    message: str
    model: str | None = None
    pii_guard: bool = True
    party_role: str = "neutral"


@router.post("/api/chat")
@limiter.limit("40/minute")
async def chat(request: Request, req: ChatRequest, user: AuthUser = Depends(get_current_user)):
    """Luồng hội thoại đối thoại pháp lý thời gian thực qua Server-Sent Events (SSE)"""
    _consume_guest_quota_or_raise(request, user)
    text = req.message.strip()
    if not text:
        raise HTTPException(400, "Tin nhắn trống")
    if len(text) > 10000:
        raise HTTPException(400, "Tin nhắn vượt quá giới hạn tối đa 10.000 ký tự.")

    # 1. Input Guardrails: Chống Prompt Injection & Jailbreak Defense
    is_safe, guard_cat, guard_msg = check_input_guardrails(text)
    if not is_safe:
        def stream_guardrail():
            yield guard_msg
        return StreamingResponse(
            stream_guardrail(),
            media_type="text/plain; charset=utf-8",
            headers={"X-Guardrail-Blocked": "true", "X-Category": guard_cat},
        )

    text = guard_msg  # Prompt đã được chuẩn hóa

    # 2. Smart PII Guard
    pii_count = 0
    if req.pii_guard:
        text, counts = redact_pii_report(text)
        pii_count = sum(counts.values())

    selected_model = resolve_model(req.model)
    selected_role = req.party_role if req.party_role in {"neutral", "party_a", "party_b", "employee"} else "neutral"

    with _lock:
        if req.session_id and req.session_id in SESSIONS:
            session = SESSIONS[req.session_id]
            if not can_access_session(session, user):
                raise HTTPException(403, "Bạn không có quyền trò chuyện trong phiên thẩm định này")
        else:
            sid = uuid.uuid4().hex[:12]
            session = {
                "id": sid,
                "owner_id": user.id,
                "owner_email": user.email,
                "title": text[:48] + ("…" if len(text) > 48 else ""),
                "file_name": None,
                "doc_context": "",
                "audit": None,
                "pii": None,
                "messages": [],
                "updated": time.time(),
            }
            SESSIONS[sid] = session

        history = list(session["messages"])
        session["messages"].append({"role": "user", "type": "text", "content": text})
        session["updated"] = time.time()
        save_store()

        context = session.get("doc_context", "")
        if not context and session.get("audit"):
            context = json.dumps(session["audit"], ensure_ascii=False)

    # Băm toàn bộ nội dung tài liệu + góc nhìn (SHA-256) tránh va chạm Cache giữa 2 hợp đồng hoặc 2 góc nhìn khác nhau
    raw_doc_key = hashlib.sha256(context.encode("utf-8")).hexdigest() if context else "no_doc"
    doc_hash = f"{raw_doc_key}::{selected_role}"

    # 3. Semantic Caching Engine (Zero-Cost Sub-50ms Response)
    t_cache = time.perf_counter()
    cached_result = get_semantic_cache().get(text, doc_context_hash=doc_hash)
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
                    yield f"\n⚠️ Đã xảy ra lỗi khi kết nối mô hình AI: {payload}"
                else:
                    break
        finally:
            full_reply = "".join(parts).strip()
            duration_ms = (time.time() - t_start) * 1000

            # Chống Cache Poisoning: Chỉ lưu cache khi stream thành công và có nội dung thực tế
            if not stream_failed and len(full_reply) >= 10:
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
                if full_reply:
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
            "Cache-Control": "no-cache"
        },
    )
