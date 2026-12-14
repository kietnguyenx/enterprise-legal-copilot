"""Regression checks for upgrade functionality and edge cases."""
from io import BytesIO
from zipfile import ZipFile

from docx import Document

from src.contradictions import _parse_vietnamese_integer, detect_internal_contradictions
from src.docx_redline import make_tracked_redline
from src.version_diff import compare_contract_texts


def test_parses_general_vietnamese_money_amounts():
    cases = {
        "năm mươi triệu": 50_000_000,
        "ba trăm hai mươi lăm triệu": 325_000_000,
        "một tỷ hai trăm triệu": 1_200_000_000,
        "một trăm lẻ năm nghìn": 105_000,
        "hai mươi mốt triệu": 21_000_000,
    }
    for phrase, expected in cases.items():
        assert _parse_vietnamese_integer(phrase) == expected


def test_detects_numeric_and_written_amount_mismatch():
    text = "Điều 1\nGiá trị hợp đồng: 100.000.000 VNĐ (Bằng chữ: Một trăm năm mươi triệu đồng)."
    findings = detect_internal_contradictions(text)
    assert any(item["type"] == "amount_mismatch" for item in findings), findings


def test_detects_conflicting_payment_deadlines():
    text = "Điều 1\nThanh toán trong 5 ngày làm việc.\nĐiều 2\nThanh toán trong 15 ngày kể từ ngày nhận hóa đơn."
    assert any(item["type"] == "deadline_mismatch" for item in detect_internal_contradictions(text))


def test_detects_ghost_article_reference():
    text = "Điều 14\n1. Một.\n2. Hai.\nTheo Khoản 3 Điều 14."
    assert any(item["type"] == "ghost_reference" for item in detect_internal_contradictions(text))


def test_detects_hanoi_and_arbitration_forum_conflict():
    text = "Điều 8\nTranh chấp do Tòa án nhân dân TP. Hà Nội giải quyết.\nĐiều 12\nTranh chấp giải quyết tại Trọng tài thương mại."
    assert any(item["type"] == "dispute_forum_mismatch" for item in detect_internal_contradictions(text))


def test_version_diff_flags_penalty_change_and_risk_delta():
    result = compare_contract_texts("Điều 1. Phạt vi phạm 5%.", "Điều 1. Phạt vi phạm 10%.")
    assert result["substantive_count"] == 1
    assert result["risk_delta"] > 0


def _docx_with_paragraphs(*texts):
    stream = BytesIO()
    doc = Document()
    for text in texts:
        doc.add_paragraph(text)
    doc.save(stream)
    return stream.getvalue()


def test_docx_redline_contains_native_revisions_and_comment():
    result = make_tracked_redline(_docx_with_paragraphs("Phạt vi phạm 20% giá trị hợp đồng."), "Phạt vi phạm 20%", "Phạt vi phạm 8%")
    with ZipFile(BytesIO(result)) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
        assert "<w:del " in xml and "<w:ins " in xml
        assert "commentRangeStart" in xml and "word/comments.xml" in archive.namelist()
        assert "FF0000" in xml and "0000FF" in xml


def test_docx_redline_applies_batch_with_unique_revision_and_comment_ids():
    source = _docx_with_paragraphs("Phạt vi phạm 20% giá trị hợp đồng.", "Thanh toán sau 90 ngày.")
    changes = [
        {"original": "Phạt vi phạm 20%", "revised": "Phạt vi phạm 8%", "comment": "Điều 1"},
        {"original": "Thanh toán sau 90 ngày", "revised": "Thanh toán sau 30 ngày", "comment": "Điều 2"},
    ]
    result = make_tracked_redline(source, changes)
    with ZipFile(BytesIO(result)) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
        comments = archive.read("word/comments.xml").decode("utf-8")
        assert xml.count("<w:del ") == 2 and xml.count("<w:ins ") == 2
        assert 'w:id="1"' in xml and 'w:id="3"' in xml
        assert comments.count("<w:comment ") == 2
        assert 'w:id="0"' in comments and 'w:id="1"' in comments
    reopened = Document(BytesIO(result))
    assert len(reopened.paragraphs) == 2


def test_docx_redline_batch_failure_is_atomic_for_missing_source():
    source = _docx_with_paragraphs("Một điều khoản khác.")
    changes = [{"original": "Không có", "revised": "Đề xuất"}]
    try:
        make_tracked_redline(source, changes)
    except ValueError as exc:
        assert "Không tìm thấy" in str(exc)
    else:
        raise AssertionError("Expected missing source clause to fail safely")


def test_reranker_failure_falls_back_to_rrf_order():
    from src.legal_kb import LegalRAGEngine

    candidates = [
        {"law_id": "first", "rrf_score": 0.03},
        {"law_id": "second", "rrf_score": 0.02},
    ]

    class BrokenReranker:
        def predict(self, pairs, show_progress_bar=False):
            raise RuntimeError("model unavailable")

    assert LegalRAGEngine._rerank_candidates("query", candidates, BrokenReranker()) == candidates


def test_all_bundled_laws_are_moj_reviewed_central_statutes():
    import json
    from pathlib import Path

    laws_dir = Path(__file__).resolve().parent.parent / "data" / "laws"
    json_files = sorted(laws_dir.glob("*.json"))
    assert json_files, "Kho luật không được để trống"
    total = 0
    for fp in json_files:
        records = json.loads(fp.read_text(encoding="utf-8"))
        assert isinstance(records, list) and records
        for rec in records:
            total += 1
            assert rec.get("reviewed_by_moj") is True, f"{fp.name}:{rec.get('id')} chưa được MOJ kiểm duyệt"
            assert rec.get("moj_review_status") in {"RV_DONE", "FPT_RV_DONE"}
            assert "vbpl.vn" in str(rec.get("source_url", ""))
            assert "wikisource" not in str(rec.get("source_url", "")).lower()
            assert "hết hiệu lực toàn bộ" not in str(rec.get("eff_status", "")).lower()
    assert total >= 500


def test_detects_multiple_amount_mismatches_across_clauses():
    text = (
        "Điều 2\nGiá trị hợp đồng: 100.000.000 VNĐ (Bằng chữ: Một trăm năm mươi triệu đồng).\n"
        "Điều 5\nSố tiền đặt cọc: 20.000.000 VNĐ (Bằng chữ: Ba mươi triệu đồng)."
    )
    mismatches = [x for x in detect_internal_contradictions(text) if x["type"] == "amount_mismatch"]
    assert len(mismatches) == 2


def test_safe_parse_fallback_includes_frontend_canonical_keys():
    from src.analyzer import _safe_parse_audit_json

    fallback = _safe_parse_audit_json("not valid json {{{")
    assert fallback.get("executive_summary")
    assert isinstance(fallback.get("negotiation_scenarios"), dict)
    assert "strategy" in fallback["negotiation_scenarios"]["balanced"]


def test_legal_kb_reads_docx_law_files(tmp_path):
    from src.legal_kb import LegalRAGEngine

    doc = Document()
    doc.add_paragraph("Điều 1. Quy định mẫu nội bộ về trần phạt vi phạm không quá 8% giá trị phần nghĩa vụ bị vi phạm.")
    docx_file = tmp_path / "noi_bo_luat.docx"
    doc.save(docx_file)

    engine = LegalRAGEngine.__new__(LegalRAGEngine)
    engine.laws_dir = tmp_path
    docs, _ = engine._read_all_law_files()
    assert len(docs) == 1
    assert "8%" in docs[0]["content"]


def test_api_laws_list_supports_pagination_and_filter():
    from fastapi.testclient import TestClient
    import server

    client = TestClient(server.app)
    res = client.get("/api/laws/list?limit=10&offset=0&q=301")
    assert res.status_code == 200
    body = res.json()
    assert len(body["laws"]) <= 10
    assert body["total_in_db"] >= 500
    assert body["total"] >= 1


def test_redline_docx_endpoint_strips_mark_tags_safely():
    from fastapi.testclient import TestClient
    import server
    from src.services.session_service import SESSIONS, _lock

    sid = "test_redline_mark_strip"
    with _lock:
        SESSIONS[sid] = {
            "id": sid,
            "owner_id": "guest",
            "owner_email": "",
            "title": "Test",
            "audit": {
                "redline_diff": {
                    "original": "<mark>Phạt vi phạm 20%</mark>",
                    "revised": "Phạt vi phạm 8%",
                    "clause_title": "Điều 5",
                }
            },
            "pii_vault": {},
            "messages": [],
        }
    try:
        client = TestClient(server.app)
        docx_bytes = _docx_with_paragraphs("Phạt vi phạm 20% giá trị hợp đồng.")
        res = client.post(
            f"/api/sessions/{sid}/redline-docx",
            files={"file": ("contract.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        )
        assert res.status_code == 200
        with ZipFile(BytesIO(res.content)) as zf:
            xml = zf.read("word/document.xml").decode("utf-8")
            assert "<w:del " in xml and "<w:ins " in xml
    finally:
        with _lock:
            SESSIONS.pop(sid, None)


def test_require_admin_blocks_unauthenticated_guest_and_alg_none_jwt(monkeypatch):
    import base64
    import json
    import time
    from fastapi.testclient import TestClient
    import server
    from src.auth import decode_supabase_jwt

    client = TestClient(server.app)
    # 1. Anonymous guest without any credentials must be blocked with 401
    res_guest = client.post("/api/cache/clear")
    assert res_guest.status_code == 401

    # 2. Forged alg="none" JWT must be rejected even when SUPABASE_JWT_SECRET is set
    monkeypatch.setenv("SUPABASE_JWT_SECRET", "unit_test_secret_key_999")
    b64 = lambda obj: base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")
    forged = f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': 'attacker', 'email': 'admin@securedoc.ai', 'exp': time.time() + 3600})}."
    assert decode_supabase_jwt(forged) is None
    res_forged = client.post("/api/cache/clear", headers={"Authorization": f"Bearer {forged}"})
    assert res_forged.status_code == 401


def test_pii_vault_does_not_corrupt_longer_digit_sequences():
    from src.privacy import redact_pii_vault

    sample = "CCCD Bên B: 079203001. Mã hợp đồng tham chiếu: 07920300199999."
    cleaned, counts, _ = redact_pii_vault(sample)
    assert "[ID_01]" in cleaned
    assert "[ID_01]99999" not in cleaned
    assert counts["id"] == 1


def test_db_session_hydration_restores_history_after_memory_wipe():
    import asyncio
    import time
    from src.database import init_db, db_save_session, db_delete_sessions
    from src.services.session_service import SESSIONS, _lock, hydrate_sessions_from_db

    sid = "test_hydrate_roundtrip"
    payload = {
        "id": sid,
        "owner_id": "local_test_owner",
        "title": "Hợp đồng thuê kho vận",
        "file_name": "HD_KhoVan.docx",
        "file_size": "24 KB",
        "doc_context": "Điều 1: Đối tượng hợp đồng thuê kho.",
        "audit": {"risk_score": 65, "risk_level": "MEDIUM RISK", "risk_counts": {"high": 1, "medium": 2, "low": 3}},
        "pii_vault": {"[PHONE_01]": "0912345678"},
        "messages": [{"role": "user", "type": "text", "content": "Kiểm tra Điều 1"}],
        "updated": time.time(),
    }

    async def _run():
        await init_db()
        ok = await db_save_session(payload)
        assert ok is True
        with _lock:
            SESSIONS.pop(sid, None)
        assert sid not in SESSIONS
        merged = await hydrate_sessions_from_db()
        assert merged >= 1
        assert sid in SESSIONS
        assert SESSIONS[sid]["doc_context"] == "Điều 1: Đối tượng hợp đồng thuê kho."
        assert SESSIONS[sid]["audit"]["risk_score"] == 65
        await db_delete_sessions([sid])

    try:
        asyncio.run(_run())
    finally:
        with _lock:
            SESSIONS.pop(sid, None)


def test_chat_prompt_and_proxy_ip_respect_party_role_and_anti_spoofing():
    from starlette.requests import Request
    from src.prompts import build_chat_prompt
    from src.limiter import get_real_client_ip

    p_emp = build_chat_prompt("", "Điều khoản thử việc này có hợp pháp không?", party_role="employee")
    p_a = build_chat_prompt("", "Điều khoản thử việc này có hợp pháp không?", party_role="party_a")
    assert "Người lao động" in p_emp
    assert "Bên A" in p_a
    assert p_emp != p_a

    # Client spoofs leftmost X-Forwarded-For, proxy appends real IP at end
    scope = {
        "type": "http",
        "headers": [(b"x-forwarded-for", b"1.2.3.4, 203.0.113.77")],
        "client": ("10.0.0.1", 50000),
    }
    req = Request(scope)
    assert get_real_client_ip(req) == "203.0.113.77"


def test_production_health_and_telemetry_rbac(monkeypatch):
    from fastapi.testclient import TestClient
    import server
    from src.auth import _get_admin_emails

    monkeypatch.setenv("RENDER", "true")
    client = TestClient(server.app)

    # Public liveness probe on Render must return 200 minimal payload (not crash 500 or leak internals)
    r_pub = client.get("/api/health")
    assert r_pub.status_code == 200
    assert r_pub.json() == {"status": "online"}

    # Non-admin blocked from production telemetry
    r_tel_pub = client.get("/api/telemetry")
    assert r_tel_pub.status_code == 403

    # Admin still sees full diagnostics
    admin_email = next(iter(_get_admin_emails()))
    r_adm = client.get("/api/health", headers={"X-User-Email": admin_email})
    assert r_adm.status_code == 200
    assert "database" in r_adm.json()


def test_ssrf_blocks_redirect_to_localhost(monkeypatch):
    import httpx
    import pytest
    from src.legal_sync import sync_law_from_url

    class _FakeResp:
        is_redirect = True
        headers = {"location": "http://127.0.0.1:8000/api/health"}
        text = ""

        def raise_for_status(self):
            pass

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, headers=None):
            return _FakeResp()

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    with pytest.raises(ValueError, match="SSRF"):
        sync_law_from_url("https://example.com/public-law")


def test_feedback_blocks_cross_user_session_and_free_models_cost_zero():
    from fastapi.testclient import TestClient
    import server
    from src.services.session_service import SESSIONS, _lock
    from src.telemetry import calculate_cost

    assert calculate_cost(10000, 5000, "google/gemma-4-31b-it:free") == 0.0
    assert calculate_cost(10000, 5000, "openrouter/free") == 0.0

    sid = "test_owner_only_feedback"
    with _lock:
        SESSIONS[sid] = {
            "id": sid,
            "owner_id": "local_owner_abc",
            "title": "Private",
            "messages": [],
        }
    try:
        client = TestClient(server.app)
        res = client.post(
            "/api/feedback",
            headers={"X-User-Email": "stranger@othercompany.vn"},
            json={"session_id": sid, "rating": "dislike", "user_correction": "spam"},
        )
        assert res.status_code == 403
    finally:
        with _lock:
            SESSIONS.pop(sid, None)


def test_bm25_preindexed_search_is_fast_and_accurate():
    import time
    from src.legal_kb import get_rag_engine

    engine = get_rag_engine()
    assert len(engine._bm25_tfs) == len(engine.documents) >= 500
    t0 = time.perf_counter()
    hits = engine._bm25_search("mức phạt vi phạm tối đa 8% giá trị phần nghĩa vụ bị vi phạm Điều 301", top_k=3)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert hits and any("301" in str(h.get("article", "")) for h in hits)
    assert elapsed_ms < 25.0
