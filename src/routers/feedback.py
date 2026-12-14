"""
SecureDoc AI — Feedback & Document Export Router
Endpoints for Human-in-the-Loop (HITL) feedback and Word (.docx) report export.
"""
import time
from urllib.parse import quote
from fastapi import APIRouter, Depends, HTTPException, Response, UploadFile, File
from pydantic import BaseModel

from src.auth import AuthUser, get_current_user, can_access_session
from src.database import db_save_feedback
from src.exporter import (
    generate_audit_docx,
    generate_audit_csv,
    generate_audit_markdown,
    generate_audit_json,
    generate_audit_print_html,
)
from src.privacy import restore_pii
from src.services.session_service import SESSIONS, _lock, save_store, get_session_by_id
from src.docx_redline import make_tracked_redline

router = APIRouter(tags=["Feedback & Export"])


def _restore_pii_recursive(obj, vault: dict):
    """Đệ quy khôi phục token PII gốc trong toàn bộ cây kết quả thẩm định JSON."""
    if not vault:
        return obj
    if isinstance(obj, str):
        return restore_pii(obj, vault)
    if isinstance(obj, list):
        return [_restore_pii_recursive(item, vault) for item in obj]
    if isinstance(obj, dict):
        return {k: _restore_pii_recursive(v, vault) for k, v in obj.items()}
    return obj


class FeedbackRequest(BaseModel):
    session_id: str
    rating: str  # "like" | "dislike"
    message_index: int = -1
    user_correction: str = ""
    original_text: str = ""


@router.post("/api/feedback")
async def api_submit_feedback(req: FeedbackRequest, user: AuthUser = Depends(get_current_user)):
    """Lưu phản hồi Human-in-the-Loop (HITL) phục vụ đánh giá và Fine-tuning DPO (có kiểm tra quyền sở hữu phiên)"""
    if not req.session_id or not req.session_id.strip():
        raise HTTPException(400, "session_id không được để trống")
    if req.rating not in ("like", "dislike"):
        raise HTTPException(400, "Rating phải là 'like' hoặc 'dislike'")

    with _lock:
        if req.session_id in SESSIONS:
            sess = SESSIONS[req.session_id]
            if not can_access_session(sess, user):
                raise HTTPException(403, "Bạn không có quyền gửi đánh giá vào phiên của người dùng khác")
            if "feedbacks" not in sess:
                sess["feedbacks"] = []
            sess["feedbacks"].append({
                "rating": req.rating,
                "message_index": req.message_index,
                "user_correction": req.user_correction,
                "timestamp": time.time(),
            })
            save_store()

    # Lưu bất đồng bộ vào Database
    await db_save_feedback(
        session_id=req.session_id,
        rating=req.rating,
        message_index=req.message_index,
        user_correction=req.user_correction,
        original_text=req.original_text,
    )
    return {"status": "success", "message": "Cảm ơn bạn đã phản hồi để hoàn thiện mô hình!"}


@router.get("/api/sessions/{sid}/export")
def export_report(
    sid: str,
    fmt: str = "docx",
    restore_original_pii: bool = False,
    user: AuthUser = Depends(get_current_user),
):
    """Xuất báo cáo thẩm định hợp đồng đa định dạng (docx, pdf, csv, md, json), hỗ trợ giải mã PII gốc"""
    fmt_clean = (fmt or "docx").strip().lower()
    if fmt_clean not in ("docx", "pdf", "csv", "md", "json"):
        raise HTTPException(400, "Định dạng xuất không hỗ trợ. Chọn: docx, pdf, csv, md, json")

    with _lock:
        s = get_session_by_id(sid)
        if not can_access_session(s, user):
            raise HTTPException(403, "Bạn không có quyền xuất báo cáo của phiên thẩm định này")
        if not s.get("audit"):
            raise HTTPException(400, "Phiên này chưa có kết quả thẩm định")
        audit_payload = s["audit"]
        if restore_original_pii and s.get("pii_vault"):
            audit_payload = _restore_pii_recursive(audit_payload, s["pii_vault"])
        file_name = s.get("file_name") or "Tai_lieu"
        stem = file_name.rsplit(".", 1)[0]

    suffix = "_GiaiMa_PII" if restore_original_pii else ""

    if fmt_clean == "pdf":
        content = generate_audit_print_html(file_name, audit_payload)
        return Response(content, media_type="text/html; charset=utf-8")
    if fmt_clean == "csv":
        content = generate_audit_csv(file_name, audit_payload)
        return Response(
            content,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''Bao_Cao_Tham_Dinh_{quote(stem)}{suffix}.csv"},
        )
    if fmt_clean == "md":
        content = generate_audit_markdown(file_name, audit_payload)
        return Response(
            content,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''Bao_Cao_Tham_Dinh_{quote(stem)}{suffix}.md"},
        )
    if fmt_clean == "json":
        content = generate_audit_json(file_name, audit_payload)
        return Response(
            content,
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''Bao_Cao_Tham_Dinh_{quote(stem)}{suffix}.json"},
        )

    content = generate_audit_docx(file_name, audit_payload)
    return Response(
        content,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''Bao_Cao_Tham_Dinh_{quote(stem)}{suffix}.docx"},
    )


@router.post("/api/sessions/{sid}/redline-docx")
async def export_tracked_redline(
    sid: str,
    file: UploadFile = File(...),
    user: AuthUser = Depends(get_current_user),
):
    """Apply the session's proposed redline to an uploaded source DOCX with native Word revision markup."""
    if not (file.filename or "").lower().endswith(".docx"):
        raise HTTPException(400, "Tệp nguồn phải là .docx")
    original_bytes = await file.read()
    if len(original_bytes) > 15 * 1024 * 1024:
        raise HTTPException(413, "Tệp DOCX vượt quá 15 MB")
    with _lock:
        session = get_session_by_id(sid)
        if not can_access_session(session, user):
            raise HTTPException(403, "Bạn không có quyền xuất redline của phiên này")
        audit = session.get("audit") or {}
        redlines = audit.get("redline_diffs") or audit.get("redline_diff") or {}
        if isinstance(redlines, dict):
            redlines = [redlines]
        if not isinstance(redlines, list) or not redlines:
            raise HTTPException(422, "Phiên này chưa có đề xuất redline")
        import re as _re
        def _strip_tags(val: str) -> str:
            return _re.sub(r"</?(?:mark|b|strong|em|i|span)[^>]*>", "", str(val or ""), flags=_re.I).strip()

        changes = [{
            "original": _strip_tags(item.get("original") or ""),
            "revised": _strip_tags(item.get("revised") or ""),
            "comment": str(item.get("comment") or "Đề xuất sửa tại " + str(item.get("clause_title") or item.get("ref") or "điều khoản")),
        } for item in redlines if isinstance(item, dict) and _strip_tags(item.get("original") or "") and _strip_tags(item.get("revised") or "")]
        if not changes:
            raise HTTPException(422, "Phiên này chưa có cặp câu gốc/đề xuất hợp lệ để tạo redline")
        vault = session.get("pii_vault") or {}
    if vault:
        changes = [{**item, "original": restore_pii(item["original"], vault), "revised": restore_pii(item["revised"], vault)} for item in changes]
    try:
        content = make_tracked_redline(original_bytes, changes)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return Response(content, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    headers={"Content-Disposition": "attachment; filename=SecureDoc_Tracked_Redline.docx"})
