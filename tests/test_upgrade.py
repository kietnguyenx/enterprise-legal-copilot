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
    json_files = [fp for fp in sorted(laws_dir.glob("*.json")) if fp.name != "index_manifest.json"]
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


def test_candidate_index_validation_atomic_swap_and_rollback(tmp_path):
    import numpy as np
    import pytest
    from src.legal_kb import LegalRAGEngine

    engine = LegalRAGEngine.__new__(LegalRAGEngine)
    engine.laws_dir = tmp_path
    engine.documents = []
    engine.embeddings = None
    engine._bm25_tfs, engine._bm25_dfs, engine._bm25_avgdl = [], {}, 1.0

    docs_v1 = [
        {
            "law_id": "LTM_301",
            "law_name": "Luật Thương mại 2005",
            "article": "Điều 301",
            "title": "Mức phạt vi phạm",
            "content": "Mức phạt đối với vi phạm nghĩa vụ hợp đồng không quá 8% giá trị phần nghĩa vụ bị vi phạm.",
            "reviewed_by_moj": True,
            "eff_status": "Còn hiệu lực",
            "source_url": "https://vbpl.vn/van-ban/chi-tiet/van-ban--26117",
        }
    ]
    vecs_v1 = np.ones((1, 8), dtype=np.float32)
    m1 = engine.publish_candidate_index(
        docs_v1,
        vecs_v1,
        corpus_hash="hash_v1_12345678",
        strict_moj=True,
        min_recall_at_5=1.0,
        smoke_queries=[("mức phạt vi phạm tối đa 8%", "301")],
    )
    assert engine.cache_path.exists()
    assert engine.manifest_path.exists()
    assert m1["article_count"] == 1
    assert m1["embedding_dim"] == 8

    # Rejected candidate (unreviewed draft) MUST NOT overwrite active index
    bad_docs = [{**docs_v1[0], "reviewed_by_moj": False}]
    with pytest.raises(ValueError, match="kiểm duyệt Bộ Tư pháp"):
        engine.publish_candidate_index(bad_docs, vecs_v1, corpus_hash="bad_hash", strict_moj=True, smoke_queries=[])
    assert not engine.candidate_cache_path.exists()
    assert engine.get_index_manifest()["corpus_hash"] == "hash_v1_12345678"

    # Publish v2 -> creates .vector_cache.prev.pkl -> rollback restores v1
    docs_v2 = docs_v1 + [
        {
            "law_id": "BLDS_468",
            "law_name": "Bộ luật Dân sự 2015",
            "article": "Điều 468",
            "title": "Lãi suất",
            "content": "Lãi suất vay theo thỏa thuận không vượt quá 20%/năm.",
            "reviewed_by_moj": True,
            "eff_status": "Còn hiệu lực",
            "source_url": "https://vbpl.vn/van-ban/chi-tiet/van-ban--95942",
        }
    ]
    vecs_v2 = np.ones((2, 8), dtype=np.float32)
    m2 = engine.publish_candidate_index(
        docs_v2,
        vecs_v2,
        corpus_hash="hash_v2_87654321",
        strict_moj=True,
        min_recall_at_5=1.0,
        smoke_queries=[("mức phạt vi phạm 8%", "301"), ("lãi suất vay 20%", "468")],
    )
    assert m2["article_count"] == 2
    assert engine.prev_cache_path.exists()

    rolled = engine.rollback_index()
    assert rolled["article_count"] == 1
    assert len(engine.documents) == 1


def test_ci_deterministic_eval_gate_runs_offline():
    from scripts.eval_rag import run_ci_gate

    report = run_ci_gate(min_bm25_recall5=0.90)
    assert report["passed"] is True
    assert report["corpus_articles"] >= 500
    assert report["bm25_smoke"]["recall_at_5"] >= 0.90
    assert report["pii_accuracy_pct"] == 100.0
    assert report["guardrails_block_rate_pct"] == 100.0


def test_langfuse_optional_tracing_and_prompt_versioning(monkeypatch):
    import src.telemetry as tel
    from src.prompts import PROMPT_VERSION

    dispatched = []
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-real-unit-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-real-unit-test")
    monkeypatch.setattr(tel, "_dispatch_langfuse_batch", lambda batch, pub, sec, host: (dispatched.append((batch, pub, host)) or True))

    assert tel.is_langfuse_enabled() is True
    trace = tel.AuditTraceContext(
        "unit_test_contract_audit",
        prompt_version=PROMPT_VERSION,
        perspective_lens="party_b",
        model_name="google/gemma-4-31b-it:free",
        cache_hit=False,
        session_id="sess_lf_01",
    )
    trace.add_span("ETL/OCR", duration_ms=12.4)
    trace.add_span("PII Redact", duration_ms=1.8, metadata={"masked": 2})
    trace.add_span("Hybrid RAG + Rerank", duration_ms=18.2)
    trace.add_span("Auditor LLM", kind="GENERATION", model="google/gemma-4-31b-it:free", duration_ms=920.5)
    summary = trace.finish(sync_flush=True, metadata={"risk_score": 74})

    assert summary["langfuse_flushed"] is True
    assert f"prompt:{PROMPT_VERSION}" in summary["tags"]
    assert "lens:party_b" in summary["tags"]
    assert "provider:openrouter" in summary["tags"]
    assert len(dispatched) == 1
    batch_events = dispatched[0][0]
    event_types = [e["type"] for e in batch_events]
    assert "trace-create" in event_types
    assert "span-create" in event_types
    assert "generation-create" in event_types


def test_mcp_legal_server_tools_and_jsonrpc():
    import json
    from src.mcp_legal_server import handle_jsonrpc_message

    init_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp["result"]["serverInfo"]["name"] == "securedoc-ai-legal-kb"

    list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert tool_names == {"search_vietnamese_law", "redact_pii", "detect_contract_contradictions"}

    law_call = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "search_vietnamese_law", "arguments": {"query": "mức phạt vi phạm tối đa 8%", "top_k": 3}},
        }
    )
    assert law_call["result"]["isError"] is False
    law_payload = json.loads(law_call["result"]["content"][0]["text"])
    assert law_payload["count"] >= 1
    assert any("301" in str(r.get("article", "")) for r in law_payload["results"])

    pii_call = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "redact_pii", "arguments": {"text": "Liên hệ 0912345678, giá trị hợp đồng 500000000 VND."}},
        }
    )
    pii_payload = json.loads(pii_call["result"]["content"][0]["text"])
    assert "[PHONE_01]" in pii_payload["redacted_text"]
    assert "500000000" in pii_payload["redacted_text"]

    contra_call = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "detect_contract_contradictions",
                "arguments": {"text": "Điều 2\nGiá trị hợp đồng: 100.000.000 VNĐ (Bằng chữ: Hai trăm triệu đồng)."},
            },
        }
    )
    contra_payload = json.loads(contra_call["result"]["content"][0]["text"])
    assert contra_payload["count"] >= 1


def test_provider_ab_comparison_skips_unconfigured_cleanly(monkeypatch):
    from scripts.eval_rag import run_provider_comparison
    import src.llm.ollama_provider as ol

    monkeypatch.setenv("GEMINI_API_KEY", "dummy_ci_key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "your_openrouter_api_key_here")
    monkeypatch.setattr(ol, "check_ollama_status", lambda force=False: False)

    summary = run_provider_comparison(models=["gemini-3.5-flash-lite", "openrouter/free", "ollama:qwen3.5"])
    assert summary["clauses_in_sample"] == 4
    assert all(r["status"].startswith("skipped") for r in summary["results"])


def test_es256_oauth_jwt_and_frontend_script_order(monkeypatch):
    import base64
    import json
    import time
    from pathlib import Path
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
    from fastapi.testclient import TestClient
    import server
    import src.auth as auth_mod

    # 1. Generate an ephemeral ECDSA P-256 keypair simulating Supabase GoTrue ES256 JWKS
    priv_key = ec.generate_private_key(ec.SECP256R1())
    pub_nums = priv_key.public_key().public_numbers()
    b64u = lambda b: base64.urlsafe_b64encode(b).decode("ascii").rstrip("=")
    mock_jwk = {
        "kty": "EC",
        "crv": "P-256",
        "alg": "ES256",
        "kid": "test-es256-kid",
        "x": b64u(pub_nums.x.to_bytes(32, "big")),
        "y": b64u(pub_nums.y.to_bytes(32, "big")),
    }
    monkeypatch.setattr(auth_mod, "_fetch_supabase_jwks", lambda force_refresh=False: {"test-es256-kid": mock_jwk})
    # Even when SUPABASE_JWT_SECRET (HS256) is configured on Render, ES256 Google OAuth tokens must verify
    monkeypatch.setenv("SUPABASE_JWT_SECRET", "prod_hs256_secret_key")

    header_b64 = b64u(json.dumps({"alg": "ES256", "typ": "JWT", "kid": "test-es256-kid"}).encode("utf-8"))
    payload_b64 = b64u(
        json.dumps(
            {
                "sub": "google-oauth-uid-1",
                "email": "nguyendaoanhkiet2606@gmail.com",
                "user_metadata": {"full_name": "Nguyễn Kiệt"},
                "exp": int(time.time()) + 3600,
            }
        ).encode("utf-8")
    )
    signing_input = f"{header_b64}.{payload_b64}".encode("utf-8")
    der_sig = priv_key.sign(signing_input, ec.ECDSA(hashes.SHA256()))
    r_int, s_int = decode_dss_signature(der_sig)
    raw_sig = r_int.to_bytes(32, "big") + s_int.to_bytes(32, "big")
    valid_es256_token = f"{header_b64}.{payload_b64}.{b64u(raw_sig)}"

    decoded = auth_mod.decode_supabase_jwt(valid_es256_token)
    assert decoded is not None
    assert decoded["email"] == "nguyendaoanhkiet2606@gmail.com"

    # Forged ES256 signature must be rejected
    tampered_sig = ((r_int ^ 1) % (1 << 256)).to_bytes(32, "big") + s_int.to_bytes(32, "big")
    forged_es256_token = f"{header_b64}.{payload_b64}.{b64u(tampered_sig)}"
    assert auth_mod.decode_supabase_jwt(forged_es256_token) is None

    # /api/auth/me must recognize the Google OAuth user as authenticated Admin
    client = TestClient(server.app)
    me_res = client.get("/api/auth/me", headers={"Authorization": f"Bearer {valid_es256_token}"})
    assert me_res.status_code == 200
    me_json = me_res.json()
    assert me_json["is_authenticated"] is True
    assert me_json["role"] == "admin"

    # 2. Frontend web/index.html must parse OAuth hash BEFORE loading app.js and pad Base64 '='
    index_html = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text(encoding="utf-8")
    oauth_pos = index_html.find("function parseSupabaseOAuthHash()")
    sync_pos = index_html.find("syncCurrentUserProfile();")
    app_js_pos = index_html.find('<script src="/static/app.js')
    assert 0 < oauth_pos < sync_pos < app_js_pos
    assert "base64.length % 4 !== 0" in index_html


def test_background_file_staging_streaming_audit_and_batched_rag(monkeypatch):
    import json
    import numpy as np
    from fastapi.testclient import TestClient
    import server
    import src.analyzer as analyzer_mod
    from src.legal_kb import get_rag_engine

    # 1. Verify LegalRAGEngine.retrieve_many_queries batches all queries into ONE embed_content call
    rag = get_rag_engine()
    embed_calls = []

    class _FakeEmb:
        def __init__(self, vec):
            self.values = vec

    class _FakeResp:
        def __init__(self, embs):
            self.embeddings = embs

    class _FakeModels:
        def embed_content(self, model, contents):
            embed_calls.append(contents)
            dim = rag.embeddings.shape[1] if (rag.embeddings is not None and len(rag.embeddings)) else 1536
            items = contents if isinstance(contents, list) else [contents]
            return _FakeResp([_FakeEmb(np.zeros(dim, dtype=np.float32)) for _ in items])

    class _FakeClient:
        models = _FakeModels()

    monkeypatch.setattr(rag, "_client", _FakeClient())
    batched_laws = rag.retrieve_many_queries(
        [("Phạt vi phạm hợp đồng thương mại 30%", 3), ("Đơn phương chấm dứt hợp đồng thuê", 2), ("Bảo mật dữ liệu cá nhân", 2)],
        max_laws=5,
    )
    assert len(batched_laws) >= 1
    assert len(embed_calls) == 1
    assert isinstance(embed_calls[0], list) and len(embed_calls[0]) == 3

    # 2. Stub LLM calls so streaming audit & chat-with-file run deterministically offline
    def _fake_call_llm(prompt, primary_model="gemini-3.5-flash", json_mode=False):
        if "findings" in prompt:
            return json.dumps(
                {
                    "findings": [
                        {
                            "issue": "Phạt vượt trần 8%",
                            "counterparty_argument": "Yêu cầu phạt 30% tổng giá trị",
                            "clause_ref": "Điều 2",
                            "proposed_guardrail": "Giới hạn tối đa 8% theo Điều 301 LTM",
                            "severity": "high",
                        }
                    ]
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "risk_score": 76,
                "risk_level": "HIGH RISK",
                "executive_summary": "Hợp đồng dịch vụ có điều khoản phạt 30% vượt trần pháp luật.",
                "recommendation": "Đưa mức phạt Điều 2 về tối đa 8% theo Điều 301 Luật Thương mại 2005.",
                "risk_counts": {"high": 1, "medium": 0, "low": 1},
                "clauses_reviewed": 2,
                "clauses": [
                    {"ref": "Điều 1", "topic": "Phạm vi dịch vụ", "status": "Thấp", "action": "Chấp nhận", "note": "Hợp lệ"},
                    {"ref": "Điều 2", "topic": "Phạt vi phạm 30%", "status": "Cao", "action": "Đề xuất sửa", "note": "Vượt trần 8% Điều 301 LTM"},
                ],
                "quote_ref": "Điều 2",
                "source_quote": "Bên B chịu phạt <mark>30% tổng giá trị hợp đồng</mark> nếu chậm tiến độ.",
                "redline_diff": {
                    "clause_title": "Điều 2",
                    "original": "Bên B chịu phạt 30% tổng giá trị hợp đồng nếu chậm tiến độ.",
                    "revised": "Bên B chịu phạt tối đa 8% giá trị phần nghĩa vụ bị vi phạm nếu chậm tiến độ.",
                },
                "negotiation_scenarios": {
                    "aggressive": {"title": "Cứng rắn", "strategy": "Xóa phạt"},
                    "balanced": {"title": "Cân bằng", "strategy": "Trần 8%"},
                    "conservative": {"title": "Dự phòng", "strategy": "Giới hạn thiệt hại"},
                },
            },
            ensure_ascii=False,
        )

    monkeypatch.setattr(analyzer_mod, "call_with_fallback", _fake_call_llm)
    monkeypatch.setattr(
        analyzer_mod,
        "stream_with_fallback",
        lambda prompt, primary_model="gemini-3.5-flash": iter(["Tóm tắt nhanh: ", "Tài liệu gồm 2 điều khoản chính."]),
    )
    with analyzer_mod._AUDIT_CACHE_LOCK:
        analyzer_mod._AUDIT_RESULT_CACHE.clear()

    client = TestClient(server.app)
    owner_headers = {"X-User-Email": "alice@law.vn", "X-User-Name": "Alice"}
    other_headers = {"X-User-Email": "bob@law.vn", "X-User-Name": "Bob"}
    sample_contract = (
        "HỢP ĐỒNG DỊCH VỤ\nLiên hệ: 0912345678\n"
        "Điều 1: Phạm vi dịch vụ\nBên B cung cấp giải pháp phần mềm cho Bên A.\n"
        "Điều 2: Phạt vi phạm\nBên B chịu phạt 30% tổng giá trị hợp đồng nếu chậm tiến độ.\n"
    ).encode("utf-8")

    # Stage 1 -> verify user isolation + NDJSON streaming audit
    stg1 = client.post(
        "/api/upload/stage",
        files={"file": ("hop_dong_dich_vu.txt", sample_contract, "text/plain")},
        data={"pii_guard": "true"},
        headers=owner_headers,
    )
    assert stg1.status_code == 200
    stg1_json = stg1.json()
    assert stg1_json["staged_id"].startswith("stg_")
    assert stg1_json["pii_total"] >= 1
    assert stg1_json["clauses_detected"] == 2

    # Another user must NOT be able to consume owner's staged_id
    hijack = client.post("/api/upload/stream", data={"staged_id": stg1_json["staged_id"]}, headers=other_headers)
    assert hijack.status_code == 403

    stream_res = client.post(
        "/api/upload/stream",
        data={"staged_id": stg1_json["staged_id"], "party_role": "party_b"},
        headers=owner_headers,
    )
    assert stream_res.status_code == 200
    events = [json.loads(line) for line in stream_res.text.splitlines() if line.strip()]
    event_names = [e["event"] for e in events]
    assert "pii" in event_names
    assert "complete" in event_names
    done_ev = next(e for e in events if e["event"] == "complete")
    assert done_ev["session"]["audit"]["risk_score"] == 76

    # Stage 2 -> fast conversational chat-with-file + 1-click upgrade to Live Audit Canvas
    stg2 = client.post(
        "/api/upload/stage",
        files={"file": ("BaoCaoIOT.txt", sample_contract, "text/plain")},
        data={"pii_guard": "true"},
        headers=owner_headers,
    ).json()
    chat_res = client.post(
        "/api/chat",
        json={"staged_id": stg2["staged_id"], "message": "Tóm tắt tài liệu này giúp tôi", "party_role": "neutral"},
        headers=owner_headers,
    )
    assert chat_res.status_code == 200
    assert "Tóm tắt nhanh" in chat_res.text
    chat_sid = chat_res.headers.get("X-Session-Id")
    assert chat_sid

    upgrade_res = client.post(f"/api/sessions/{chat_sid}/audit?party_role=party_b", headers=owner_headers)
    assert upgrade_res.status_code == 200
    assert upgrade_res.json()["audit"]["risk_score"] == 76


def test_non_contract_word_report_and_video_rejected_from_contract_audit(monkeypatch):
    import json
    from fastapi.testclient import TestClient
    import server
    import src.analyzer as analyzer_mod
    from src.legal_verifier import classify_contract_document

    iot_report = (
        "BÁO CÁO ĐỒ ÁN TỐT NGHIỆP\n"
        "Đề tài: Phát triển hệ thống giám sát thiết bị công nghiệp IoT và Machine Learning\n"
        "Sinh viên thực hiện: Nguyễn Văn A - Giảng viên hướng dẫn: TS. Trần B\n"
        "Chương 1: Tổng quan đề tài và phạm vi nghiên cứu\n"
        "Mục 1.1: Giới thiệu kiến trúc MQTT và ESP32\n"
        "Chương 2: Thiết kế hệ thống phần cứng và firmware\n"
        "Tài liệu tham khảo\n"
    )
    cls_report = classify_contract_document(iot_report, file_name="BaoCaoIOT.docx")
    assert cls_report["is_contract"] is False
    assert cls_report["doc_kind"] == "general_document"

    real_contract = (
        "HỢP ĐỒNG THUÊ VĂN PHÒNG\n"
        "Bên A (Bên cho thuê): Công ty TNHH X\nBên B (Bên thuê): Công ty Cổ phần Y\n"
        "Điều 1: Đối tượng và thời hạn thuê\n"
        "Điều 2: Giá thuê và phương thức thanh toán\n"
        "Điều 3: Phạt vi phạm và bồi thường thiệt hại\n"
    )
    cls_contract = classify_contract_document(real_contract, file_name="BaoCao.docx")
    assert cls_contract["is_contract"] is True
    assert cls_contract["doc_kind"] == "contract"

    client = TestClient(server.app)
    headers = {"X-User-Email": "alice@law.vn", "X-User-Name": "Alice"}

    # 1. Video file upload must be rejected immediately with 400
    vid_res = client.post(
        "/api/upload/stage",
        files={"file": ("demo_recording.mp4", b"\x00\x00\x00\x20ftypisom_fake_video_bytes_123456", "video/mp4")},
        headers=headers,
    )
    assert vid_res.status_code == 400

    # 2. Normal report staged -> is_contract=False -> /api/upload/stream refuses fake contract audit
    stg_rep = client.post(
        "/api/upload/stage",
        files={"file": ("BaoCaoIOT.txt", iot_report.encode("utf-8"), "text/plain")},
        headers=headers,
    )
    assert stg_rep.status_code == 200
    rep_meta = stg_rep.json()
    assert rep_meta["is_contract"] is False

    stream_rep = client.post("/api/upload/stream", data={"staged_id": rep_meta["staged_id"]}, headers=headers)
    events = [json.loads(line) for line in stream_rep.text.splitlines() if line.strip()]
    assert any(e.get("event") == "error" and "văn bản thông thường" in e.get("detail", "") for e in events)

    # 3. Chatting normally with non-contract report works in plain Chat Mode, and /audit upgrade is blocked (400)
    monkeypatch.setattr(
        analyzer_mod,
        "stream_with_fallback",
        lambda prompt, primary_model="gemini-3.5-flash": iter(["Đây là báo cáo kỹ thuật IoT gồm 2 chương."]),
    )
    stg_rep2 = client.post(
        "/api/upload/stage",
        files={"file": ("BaoCaoIOT.txt", iot_report.encode("utf-8"), "text/plain")},
        headers=headers,
    ).json()
    chat_rep = client.post(
        "/api/chat",
        json={"staged_id": stg_rep2["staged_id"], "message": "Tóm tắt nội dung báo cáo này"},
        headers=headers,
    )
    assert chat_rep.status_code == 200
    assert "báo cáo kỹ thuật IoT" in chat_rep.text
    rep_sid = chat_rep.headers.get("X-Session-Id")
    up_rep = client.post(f"/api/sessions/{rep_sid}/audit", headers=headers)
    assert up_rep.status_code == 400


def test_router_gemini_503_fails_over_to_openrouter_cloud(monkeypatch):
    from src.llm import router as router_mod

    gemini_calls = []
    openrouter_calls = []
    ollama_calls = []

    def _fail_gemini(prompt, model_candidate="gemini-3.5-flash", json_mode=False):
        gemini_calls.append(model_candidate)
        raise RuntimeError("503 UNAVAILABLE. {'error': {'code': 503, 'message': 'This model is currently experiencing high demand.'}}")

    def _fail_stream_gemini(prompt, model_candidate="gemini-3.5-flash"):
        gemini_calls.append(model_candidate)
        raise RuntimeError("503 UNAVAILABLE. high demand")
        yield ""  # pragma: no cover

    def _ok_openrouter(prompt, model, json_mode=False):
        openrouter_calls.append(model)
        return "openrouter-cloud-ok"

    def _ok_stream_openrouter(prompt, model):
        openrouter_calls.append(model)
        yield "openrouter-"
        yield "stream-ok"

    monkeypatch.setattr(router_mod, "call_gemini", _fail_gemini)
    monkeypatch.setattr(router_mod, "stream_gemini", _fail_stream_gemini)
    monkeypatch.setattr(router_mod, "call_openrouter", _ok_openrouter)
    monkeypatch.setattr(router_mod, "stream_openrouter", _ok_stream_openrouter)
    monkeypatch.setattr(router_mod, "has_openrouter_key", lambda: True)
    monkeypatch.setattr(router_mod, "call_ollama", lambda *a, **kw: ollama_calls.append(a) or "bad")
    monkeypatch.setattr(router_mod, "stream_ollama", lambda *a, **kw: ollama_calls.append(a) or iter(["bad"]))

    res = router_mod.call_with_fallback("Xin chào", primary_model="gemini-3.8-flash")
    assert res == "openrouter-cloud-ok"
    assert openrouter_calls[0] == "openrouter/free"
    assert ollama_calls == []

    streamed = "".join(router_mod.stream_with_fallback("Xin chào", primary_model="gemini-3.8-flash"))
    assert streamed == "openrouter-stream-ok"
    assert openrouter_calls[1] == "openrouter/free"
    assert ollama_calls == []


def test_router_all_providers_503_returns_friendly_error_without_leaking_raw_trace(monkeypatch):
    import pytest
    from src.llm import router as router_mod

    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setattr(router_mod, "has_openrouter_key", lambda: True)
    monkeypatch.setattr(
        router_mod,
        "call_gemini",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("503 UNAVAILABLE. {'error': {'code': 503}}")),
    )
    monkeypatch.setattr(
        router_mod,
        "stream_gemini",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("503 UNAVAILABLE. {'error': {'code': 503}}")),
    )
    monkeypatch.setattr(
        router_mod,
        "call_openrouter",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("429 rate limit exceeded")),
    )
    monkeypatch.setattr(
        router_mod,
        "stream_openrouter",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("429 rate limit exceeded")),
    )
    ollama_called = []
    monkeypatch.setattr(router_mod, "check_ollama_status", lambda force=False: ollama_called.append(True) or True)

    with pytest.raises(router_mod.AllProvidersUnavailableError) as exc_info:
        router_mod.call_with_fallback("Test", primary_model="gemini-3.8-flash")
    err_msg = str(exc_info.value)
    assert "quá tải tạm thời" in err_msg
    assert "Errno 111" not in err_msg
    assert "Connection refused" not in err_msg
    assert "{'error'" not in err_msg
    assert ollama_called == []

    with pytest.raises(router_mod.AllProvidersUnavailableError) as stream_exc:
        "".join(router_mod.stream_with_fallback("Test", primary_model="gemini-3.8-flash"))
    stream_msg = str(stream_exc.value)
    assert "quá tải tạm thời" in stream_msg
    assert "Errno 111" not in stream_msg
    assert "Connection refused" not in stream_msg
    assert "{'error'" not in stream_msg
    assert ollama_called == []


def test_chat_503_does_not_poison_semantic_cache_and_non_contract_prompt_branch(monkeypatch):
    from fastapi.testclient import TestClient
    from server import app
    from src.cache import get_semantic_cache
    from src.llm.router import AllProvidersUnavailableError
    from src.prompts import build_chat_prompt
    import src.analyzer as analyzer_mod

    # 1. Verify non-contract uploaded document prompt uses General Document Assistant mode (no off-topic refusal conflict)
    p_doc = build_chat_prompt(
        "Báo cáo Đồ án IoT nhóm 2: hệ thống cảm biến ESP32 đo nhiệt độ độ ẩm.",
        "Tóm tắt nội dung chính",
        is_contract_doc=False,
    )
    assert "tóm tắt, rút ý chính" in p_doc
    assert "TUYỆT ĐỐI TỪ CHỐI" in p_doc
    assert "pgAdmin" in p_doc

    # 2. Verify /api/chat returns friendly 503 message without poisoning Semantic Cache
    cache = get_semantic_cache()
    cache.clear()
    unique_q = "Mức phạt vi phạm hợp đồng thương mại theo Điều 301 Luật Thương mại 2005 là bao nhiêu phần trăm?"

    def _always_503(*args, **kwargs):
        raise AllProvidersUnavailableError("Máy chủ AI hiện đang quá tải tạm thời do lưu lượng truy cập cao.")
        yield ""  # pragma: no cover

    monkeypatch.setattr(analyzer_mod, "stream_with_fallback", _always_503)
    client = TestClient(app)
    r1 = client.post("/api/chat", json={"message": unique_q, "model": "gemini-3.8-flash"})
    assert r1.status_code == 200
    assert "quá tải tạm thời" in r1.text
    assert "Đã xảy ra lỗi khi kết nối" not in r1.text
    assert cache.get(unique_q, doc_context_hash="no_doc::neutral") is None


def test_router_transient_503_retries_primary_once_before_failover(monkeypatch):
    from src.llm import router as router_mod

    monkeypatch.setenv("LLM_TRANSIENT_RETRY_DELAY", "0")
    attempts = {"call": 0, "stream": 0}

    def _flaky_gemini(prompt, model_candidate="gemini-3.5-flash", json_mode=False):
        attempts["call"] += 1
        if attempts["call"] == 1:
            raise RuntimeError("503 UNAVAILABLE: high demand")
        return f"recovered:{model_candidate}"

    def _flaky_stream_gemini(prompt, model_candidate="gemini-3.5-flash"):
        attempts["stream"] += 1
        if attempts["stream"] == 1:
            raise RuntimeError("503 UNAVAILABLE: overloaded")
        yield f"stream-recovered:{model_candidate}"

    monkeypatch.setattr(router_mod, "call_gemini", _flaky_gemini)
    monkeypatch.setattr(router_mod, "stream_gemini", _flaky_stream_gemini)

    assert router_mod.call_with_fallback("Test", primary_model="gemini-3.8-flash") == "recovered:gemini-3.8-flash"
    assert attempts["call"] == 2
    assert "".join(router_mod.stream_with_fallback("Test", primary_model="gemini-3.8-flash")) == "stream-recovered:gemini-3.8-flash"
    assert attempts["stream"] == 2


def test_chat_regenerate_bypasses_cache_and_replaces_last_assistant_turn(monkeypatch):
    from fastapi.testclient import TestClient
    from server import app
    from src.cache import get_semantic_cache
    import src.analyzer as analyzer_mod
    from src.services.session_service import SESSIONS

    cache = get_semantic_cache()
    cache.clear()
    calls = {"n": 0}

    def _fake_stream(prompt, primary_model="gemini-3.5-flash"):
        calls["n"] += 1
        yield f"Câu trả lời lần {calls['n']} với model {primary_model} về Điều 301 Luật Thương mại."

    monkeypatch.setattr(analyzer_mod, "stream_with_fallback", _fake_stream)
    client = TestClient(app)
    q = "Giải thích ngắn gọn Điều 301 Luật Thương mại 2005 về mức phạt vi phạm."

    r1 = client.post("/api/chat", json={"message": q, "model": "gemini-3.5-flash"})
    assert r1.status_code == 200
    assert "lần 1" in r1.text
    sid = r1.headers["X-Session-Id"]

    # Regenerate with bypass_cache=True & regenerate=True must NOT hit cache and NOT duplicate user message
    r2 = client.post(
        "/api/chat",
        json={"session_id": sid, "message": q, "model": "openrouter/free", "bypass_cache": True, "regenerate": True},
    )
    assert r2.status_code == 200
    assert r2.headers.get("X-Cache-Hit") == "false"
    assert "lần 2" in r2.text
    assert calls["n"] == 2

    msgs = SESSIONS[sid]["messages"]
    user_msgs = [m for m in msgs if m.get("role") == "user"]
    ai_msgs = [m for m in msgs if m.get("role") == "assistant"]
    assert len(user_msgs) == 1
    assert len(ai_msgs) == 1
    assert "lần 2" in ai_msgs[0]["content"]


def test_docx_interleaved_markdown_tables_and_mistral_ocr_fallback(monkeypatch):
    import io
    from docx import Document
    import src.ingestion as ing

    doc = Document()
    doc.add_paragraph("Điều 1. Bảng giá dịch vụ")
    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Hạng mục"
    tbl.cell(0, 1).text = "Chi phí"
    tbl.cell(1, 0).text = "Bảo trì"
    tbl.cell(1, 1).text = "10.000.000 VND"
    doc.add_paragraph("Điều 2. Điều khoản phạt vi phạm 8%")
    buf = io.BytesIO()
    doc.save(buf)

    extracted = ing.extract_text_from_docx(buf.getvalue())
    pos_d1 = extracted.find("Điều 1.")
    pos_tbl = extracted.find("| Hạng mục | Chi phí |")
    pos_d2 = extracted.find("Điều 2.")
    assert 0 <= pos_d1 < pos_tbl < pos_d2
    assert "| --- | --- |" in extracted

    # Mistral OCR preferred when available, Gemini Vision fallback when unavailable
    monkeypatch.setattr(ing, "_ocr_with_mistral", lambda data, mime: "--- Trang 1 ---\nNội dung từ Mistral OCR")
    monkeypatch.setattr(ing, "_ocr_with_gemini_vision", lambda data, mime: "Nội dung từ Gemini Vision")
    assert "Mistral OCR" in ing._run_document_ocr(b"fake-pdf-bytes", "application/pdf")

    monkeypatch.setattr(ing, "_ocr_with_mistral", lambda data, mime: None)
    assert "Gemini Vision" in ing._run_document_ocr(b"fake-pdf-bytes", "application/pdf")


def test_pgvector_store_ddl_and_health_integrations_reporting(monkeypatch):
    from fastapi.testclient import TestClient
    from server import app
    from src import pgvector_store

    assert "CREATE EXTENSION IF NOT EXISTS vector" in pgvector_store.PGVECTOR_DDL_SQL
    assert f"vector({pgvector_store.PGVECTOR_DIM})" in pgvector_store.PGVECTOR_DDL_SQL
    assert "USING hnsw" in pgvector_store.PGVECTOR_DDL_SQL
    monkeypatch.delenv("PGVECTOR_ENABLED", raising=False)
    assert pgvector_store.is_pgvector_enabled() is False

    client = TestClient(app)
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert "integrations" in body
    assert "langfuse_enabled" in body["integrations"]
    assert "sentry_enabled" in body["integrations"]
    assert "mistral_ocr_enabled" in body["integrations"]
    assert "pgvector" in body["integrations"]


def test_crypto_vault_fernet_encryption_and_provider_autodetect():
    from src.crypto_vault import detect_provider_from_key, encrypt_secret, decrypt_secret, mask_api_key

    assert detect_provider_from_key("sk-proj-abc1234567890") == "openai"
    assert detect_provider_from_key("sk-ant-api03-abcdef12345") == "anthropic"
    assert detect_provider_from_key("AIzaSyDummyKey123456789") == "gemini"
    assert detect_provider_from_key("sk-or-v1-abcdef123456") == "openrouter"
    assert detect_provider_from_key("sk-any", base_url="https://api.deepseek.com/v1") == "custom"

    raw = "sk-proj-supersecret99887766"
    token = encrypt_secret(raw)
    assert raw not in token
    assert decrypt_secret(token) == raw
    masked = mask_api_key(raw)
    assert "••••" in masked
    assert masked.endswith("7766")
    assert "supersecret" not in masked


def test_workspace_encrypted_byok_keys_agent_skills_and_chat_routing(monkeypatch):
    from fastapi.testclient import TestClient
    from server import app
    from src.llm import router as router_mod

    user_a = {"X-User-Email": "alice.byok@securedoc.ai", "X-User-Name": "Alice"}
    user_b = {"X-User-Email": "bob.byok@securedoc.ai", "X-User-Name": "Bob"}

    with TestClient(app) as client:
        # Clean slate for Alice
        client.delete("/api/workspace/keys", headers=user_a)
        client.delete("/api/workspace/agents", headers=user_a)

        # 1. Add BYOK key (auto-detect Anthropic)
        add_res = client.post(
            "/api/workspace/keys",
            json={"api_key": "sk-ant-api03-testkey99881122", "model_id": "claude-sonnet-4-20250514"},
            headers=user_a,
        )
        assert add_res.status_code == 200
        key_rec = add_res.json()
        assert key_rec["provider"] == "anthropic"
        assert key_rec["model_id"] == "claude-sonnet-4-20250514"
        assert "testkey" not in str(key_rec)
        key_id = key_rec["id"]

        # 2. Upload GitHub-style Agent .md file (and reject unsupported .exe)
        bad_up = client.post(
            "/api/workspace/agents",
            files={"file": ("virus.exe", b"MZbinary", "application/octet-stream")},
            headers=user_a,
        )
        assert bad_up.status_code == 400

        agent_md = b"# Legal Redline Agent\nAlways highlight Article 301 Commercial Law 2005 penalty cap (8%)."
        up_res = client.post(
            "/api/workspace/agents",
            files={"file": ("legal-redline-agent.md", agent_md, "text/markdown")},
            headers=user_a,
        )
        assert up_res.status_code == 200
        ag_rec = up_res.json()
        assert ag_rec["name"] == "legal-redline-agent.md"
        assert ag_rec["file_ext"] == "MD"
        assert ag_rec["enabled"] is True

        # 3. Verify User Isolation: Bob cannot see Alice's keys or agents
        bob_settings = client.get("/api/workspace/settings", headers=user_b).json()
        assert all(k["id"] != key_id for k in bob_settings["keys"])
        assert all(a["id"] != ag_rec["id"] for a in bob_settings["agents"])

        # 4. Verify /api/chat routes to BYOK provider with decrypted key + active Agent instructions
        captured = {}

        def _fake_stream_byok(prompt, byok):
            captured["prompt"] = prompt
            captured["byok"] = byok
            yield "BYOK Claude response OK."

        monkeypatch.setattr(router_mod, "stream_byok", _fake_stream_byok)
        chat_res = client.post(
            "/api/chat",
            json={"message": "Phạt vi phạm hợp đồng thương mại tối đa bao nhiêu?", "model": f"byok:{key_id}"},
            headers=user_a,
        )
        assert chat_res.status_code == 200
        assert "BYOK Claude response OK." in chat_res.text
        assert captured["byok"]["provider"] == "anthropic"
        assert captured["byok"]["model_id"] == "claude-sonnet-4-20250514"
        assert captured["byok"]["api_key"] == "sk-ant-api03-testkey99881122"
        assert "legal-redline-agent.md" in captured["prompt"]
        assert "Article 301 Commercial Law 2005" in captured["prompt"]

        # 5. Toggle agent off & delete key cleanly
        tog = client.patch(f"/api/workspace/agents/{ag_rec['id']}", json={"enabled": False}, headers=user_a)
        assert tog.status_code == 200 and tog.json()["enabled"] is False
        del_k = client.delete(f"/api/workspace/keys/{key_id}", headers=user_a)
        assert del_k.status_code == 200
        client.delete("/api/workspace/agents", headers=user_a)


def test_guardrail_blocks_pgadmin_sql_codegen_and_guest_isolation():
    from pathlib import Path
    from fastapi.testclient import TestClient
    from server import app
    from src.guardrails import check_input_guardrails
    from src.services.session_service import SESSIONS, _lock

    # 1. Code generation requests (pgAdmin4 / SQL / DDL) MUST be blocked even if mentioning "tài liệu"
    for bad_q in (
        "tạo code trên pgadmin4",
        "tạo code sql từ tài liệu thiết kế lớp này",
        "sinh script DDL create table cho PostgreSQL",
        "viết code python giúp tôi",
    ):
        ok, cat, msg = check_input_guardrails(bad_q)
        assert ok is False, f"Should have blocked: {bad_q}"
        assert cat == "out_of_scope"
        assert "Ngoài phạm vi chuyên môn" in msg

    # 2. Per-browser Guest isolation via X-Guest-Id
    g1 = {"X-Guest-Id": "guest_aaaa1111bbbb2222"}
    g2 = {"X-Guest-Id": "guest_cccc3333dddd4444"}
    sid_g1 = "test_guest_iso_g1"
    sid_legacy = "test_guest_iso_legacy"
    with _lock:
        SESSIONS[sid_g1] = {"id": sid_g1, "owner_id": g1["X-Guest-Id"], "title": "Guest 1 Private", "messages": [], "updated": 9999999999.0}
        SESSIONS[sid_legacy] = {"id": sid_legacy, "owner_id": "guest", "title": "Legacy Shared Guest", "messages": [], "updated": 9999999998.0}
    try:
        client = TestClient(app)
        # Guardrail over HTTP /api/chat
        blocked = client.post("/api/chat", json={"message": "tạo code trên pgadmin4"}, headers=g1)
        assert blocked.status_code == 200
        assert blocked.headers.get("X-Guardrail-Blocked") == "true"

        # Guest 2 must NOT see Guest 1's session OR legacy shared "guest" session
        list_g2 = client.get("/api/sessions", headers=g2).json()
        ids_g2 = {s["id"] for s in list_g2}
        assert sid_g1 not in ids_g2
        assert sid_legacy not in ids_g2
        assert client.get(f"/api/sessions/{sid_g1}", headers=g2).status_code == 403

        # Guest 1 sees ONLY Guest 1's own session
        list_g1 = client.get("/api/sessions", headers=g1).json()
        ids_g1 = {s["id"] for s in list_g1}
        assert sid_g1 in ids_g1
        assert sid_legacy not in ids_g1

        # Verify RBAC CSS final override exists after .side .nav-ghost-btn
        css = Path("web/style.css").read_text(encoding="utf-8")
        assert css.rfind(".side .nav-ghost-btn.btn-open-inspector:not(.is-admin-visible)") > css.rfind(".side .nav-ghost-btn {")
    finally:
        with _lock:
            SESSIONS.pop(sid_g1, None)
            SESSIONS.pop(sid_legacy, None)


def test_latency_optimizations_thinking_config_and_l1_vector_ram(monkeypatch):
    import numpy as np
    from src.config import DEFAULT_MODEL
    from src.llm.gemini_provider import _preferred_thinking_config, FALLBACK_MODELS
    from src.legal_kb import LegalRAGEngine
    from src import pgvector_store

    # 1. Default fast model & model-aware thinking_level config (avoid 400 INVALID_ARGUMENT on 3.x models)
    assert DEFAULT_MODEL == "gemini-3.5-flash-lite"
    assert FALLBACK_MODELS[0] == "gemini-3.5-flash-lite"
    cfg_lite = _preferred_thinking_config("gemini-3.5-flash-lite")
    cfg_38 = _preferred_thinking_config("gemini-3.8-flash")
    cfg_25 = _preferred_thinking_config("gemini-2.5-flash")
    assert str(cfg_lite.thinking_level).lower().endswith("minimal")
    assert str(cfg_38.thinking_level).lower().endswith("low")
    assert cfg_25.thinking_budget == 0

    # 2. L1 RAM vector hot-path skips remote Supabase pgvector network roundtrip when embeddings exist in RAM
    eng = LegalRAGEngine.__new__(LegalRAGEngine)
    eng.documents = [
        {"law_id": "d1", "law_name": "LTM 2005", "article": "Điều 301", "title": "Mức phạt", "content": "8%"},
        {"law_id": "d2", "law_name": "BLDS 2015", "article": "Điều 328", "title": "Đặt cọc", "content": "Cọc"},
    ]
    eng.embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    remote_calls = []
    monkeypatch.delenv("PGVECTOR_REMOTE_QUERY", raising=False)
    monkeypatch.setattr(pgvector_store, "is_pgvector_enabled", lambda: True)
    monkeypatch.setattr(
        pgvector_store,
        "query_pgvector_cosine",
        lambda qv, top_k=20: remote_calls.append(top_k) or [{"law_id": "remote", "dense_score": 0.99}],
    )

    hits_l1 = eng._dense_search_vector(np.array([1.0, 0.0], dtype=np.float32), candidate_k=2)
    assert hits_l1[0]["law_id"] == "d1"
    assert remote_calls == []

    # When PGVECTOR_REMOTE_QUERY=true, L2 remote pgvector IS queried
    monkeypatch.setenv("PGVECTOR_REMOTE_QUERY", "true")
    hits_l2 = eng._dense_search_vector(np.array([1.0, 0.0], dtype=np.float32), candidate_k=2)
    assert hits_l2[0]["law_id"] == "remote"
    assert remote_calls == [2]


def test_multiturn_bypasses_semantic_cache_and_guardrail_preserves_guest_quota(monkeypatch):
    from fastapi.testclient import TestClient
    from server import app
    from src.cache import get_semantic_cache
    import src.analyzer as analyzer_mod
    from src.routers import audit as audit_router

    cache = get_semantic_cache()
    cache.clear()
    calls = {"n": 0}

    def _fake_stream(prompt, primary_model="gemini-3.5-flash-lite"):
        calls["n"] += 1
        yield f"Phản hồi lượt {calls['n']} về Điều 328 BLDS 2015 về đặt cọc thuê văn phòng."

    monkeypatch.setattr(analyzer_mod, "stream_with_fallback", _fake_stream)
    monkeypatch.setattr(audit_router, "_get_client_ip", lambda req: "203.0.113.77")
    audit_router._GUEST_USAGE.pop("203.0.113.77", None)

    client = TestClient(app)
    hdrs = {"X-Guest-Id": "guest_9999aaaabbbbcccc"}
    q = "Hợp đồng thuê văn phòng chấm dứt trước hạn có mất tiền cọc theo Điều 328 BLDS 2015 không?"

    try:
        # Guardrail block must NOT consume guest trial quota
        g_res = client.post("/api/chat", json={"message": "tạo code trên pgadmin4"}, headers=hdrs)
        assert g_res.headers.get("X-Guardrail-Blocked") == "true"
        assert audit_router._GUEST_USAGE.get("203.0.113.77", 0) == 0

        # Turn 1 (fresh session): cache miss, stores in Semantic Cache, uses 1 quota
        r1 = client.post("/api/chat", json={"message": q}, headers=hdrs)
        assert r1.status_code == 200
        assert r1.headers.get("X-Cache-Hit") == "false"
        assert r1.headers.get("X-Accel-Buffering") == "no"
        assert audit_router._GUEST_USAGE.get("203.0.113.77", 0) == 1
        sid = r1.headers["X-Session-Id"]

        # Exact repeat in a NEW session (history empty): Semantic Cache HIT (<50ms)
        r_hit = client.post("/api/chat", json={"message": q}, headers=hdrs)
        assert r_hit.status_code == 200
        assert r_hit.headers.get("X-Cache-Hit") == "true"
        assert "lượt 1" in r_hit.text
        assert calls["n"] == 1

        # Multi-turn follow-up in SAME session (history non-empty): MUST bypass Semantic Cache
        r_follow = client.post("/api/chat", json={"session_id": sid, "message": q}, headers=hdrs)
        assert r_follow.status_code == 200
        assert r_follow.headers.get("X-Cache-Hit") == "false"
        assert "lượt 2" in r_follow.text
        assert calls["n"] == 2
    finally:
        audit_router._GUEST_USAGE.pop("203.0.113.77", None)


def test_index_html_has_no_demo_flash_and_starts_chat_only():
    from pathlib import Path

    html = Path("web/index.html").read_text(encoding="utf-8")
    assert 'id="audit" class="view view-audit is-chat-only"' in html
    for forbidden in (
        "HD_ThueVanPhong_Q4",
        "Phạt vi phạm 30%",
        "Minh Khoa",
        "khoa.nguyen@securedoc.ai",
        "Quote · Điều 5.2",
        "Risk Score 72",
    ):
        assert forbidden not in html, f"Hardcoded demo string still present in index.html: {forbidden}"
    assert 'id="global-file-input"' in html and "multiple" in html.split('id="global-file-input"')[1].split(">")[0]


def test_ingestion_image_optimization_sha256_cache_and_fast_ocr(monkeypatch):
    import io
    from PIL import Image
    import src.ingestion as ing

    assert ing._OCR_FAST_MODELS[0] == "gemini-3.1-flash-lite"

    # 1. Oversized 3200x2400 PNG must be downscaled to <=1600px JPEG automatically
    big = Image.new("RGB", (3200, 2400), color=(240, 245, 255))
    raw_buf = io.BytesIO()
    big.save(raw_buf, format="PNG")
    raw_png = raw_buf.getvalue()

    opt_bytes, opt_mime = ing._optimize_image_for_ocr(raw_png, "image/png")
    assert opt_mime == "image/jpeg"
    with Image.open(io.BytesIO(opt_bytes)) as opt_img:
        assert max(opt_img.size) <= ing._OCR_MAX_IMAGE_EDGE

    # 2. SHA-256 extraction/OCR cache prevents redundant OCR on identical uploads
    ing._EXTRACT_CACHE.clear()
    ocr_calls = {"n": 0}

    def _fake_ocr(data, mime):
        ocr_calls["n"] += 1
        return f"Điều 1. Nội dung OCR lần {ocr_calls['n']} với đầy đủ điều khoản hợp đồng."

    monkeypatch.setattr(ing, "_run_document_ocr", _fake_ocr)
    f1 = io.BytesIO(opt_bytes); f1.name = "contract_page1.jpg"
    f2 = io.BytesIO(opt_bytes); f2.name = "contract_page1_copy.jpg"
    t1 = ing.extract_text(f1)
    t2 = ing.extract_text(f2)
    assert t1 == t2
    assert ocr_calls["n"] == 1


def test_multi_image_stage_merge_and_pii_dedupe(monkeypatch):
    import io
    from fastapi.testclient import TestClient
    from server import app
    import src.ingestion as ing
    import src.analyzer as analyzer_mod
    from src.privacy import restore_pii
    from src.services.session_service import SESSIONS

    ing._EXTRACT_CACHE.clear()
    ocr_map = {
        b"IMG_PAGE_ONE_BYTES_00000001": "HỢP ĐỒNG THUÊ VĂN PHÒNG\nĐiều 1. Bên A SĐT 0912345678 cho thuê diện tích 100m2.",
        b"IMG_PAGE_TWO_BYTES_00000002": "Điều 5. Phạt vi phạm 30% giá trị hợp đồng. Liên hệ Bên B SĐT 0987654321.",
    }
    monkeypatch.setattr(ing, "_run_document_ocr", lambda data, mime: ocr_map[data])
    monkeypatch.setattr(
        analyzer_mod,
        "stream_with_fallback",
        lambda prompt, primary_model="gemini-3.5-flash-lite": iter(["Đã nhận đủ 2 trang ảnh hợp đồng."]),
    )

    client = TestClient(app)
    hdrs = {"X-Guest-Id": "guest_7777111122223333"}

    s1 = client.post(
        "/api/upload/stage",
        files={"file": ("trang1.png", io.BytesIO(b"IMG_PAGE_ONE_BYTES_00000001"), "image/png")},
        data={"pii_guard": "true"},
        headers=hdrs,
    )
    s2 = client.post(
        "/api/upload/stage",
        files={"file": ("trang2.png", io.BytesIO(b"IMG_PAGE_TWO_BYTES_00000002"), "image/png")},
        data={"pii_guard": "true"},
        headers=hdrs,
    )
    assert s1.status_code == 200 and s2.status_code == 200
    assert s1.json()["ocr_pending"] is True and s2.json()["ocr_pending"] is True
    id1, id2 = s1.json()["staged_id"], s2.json()["staged_id"]

    # Checking status resolves background OCR without consuming staged_id
    st1 = client.get(f"/api/upload/stage/{id1}/status", headers=hdrs)
    assert st1.status_code == 200
    assert st1.json()["ocr_pending"] is False
    assert st1.json()["pii_total"] >= 1

    chat_res = client.post(
        "/api/chat",
        json={
            "staged_ids": [id1, id2],
            "message": "Tóm tắt nội dung 2 trang ảnh hợp đồng này giúp tôi",
            "pii_guard": True,
        },
        headers=hdrs,
    )
    assert chat_res.status_code == 200
    sid = chat_res.headers["X-Session-Id"]
    sess = SESSIONS[sid]

    # Both pages merged in order with zero PII token collision
    assert "trang1.png" in sess["doc_context"] and "trang2.png" in sess["doc_context"]
    assert "[PHONE_01]" in sess["doc_context"] and "[PHONE_02]" in sess["doc_context"]
    assert "0912345678" not in sess["doc_context"] and "0987654321" not in sess["doc_context"]
    restored = restore_pii(sess["doc_context"], sess["pii_vault"])
    assert "0912345678" in restored and "0987654321" in restored

    # User message retains full attachments array
    user_msg = sess["messages"][0]
    assert len(user_msg.get("attachments") or []) == 2
    assert [a["file_name"] for a in user_msg["attachments"]] == ["trang1.png", "trang2.png"]
    assert sess["is_contract"] is True


def test_oauth_jwt_user_sees_legacy_email_hash_sessions_and_pytest_is_db_isolated():
    import os
    from src.auth import AuthUser, can_access_session, canonical_email_owner_id

    # 1. Pytest MUST run against isolated SQLite, never production PostgreSQL
    assert os.environ.get("DATABASE_URL", "").startswith("sqlite+aiosqlite://")

    email = "nguyendaoanhkiet2606@gmail.com"
    email_hash_owner = canonical_email_owner_id(email)
    oauth_user = AuthUser(
        id="b99fa67f-c80c-4d7b-a5d7-1482a7e3dd14",
        email=email,
        name="Nguyễn Kiệt",
        role="admin",
        is_authenticated=True,
    )
    local_user = AuthUser(
        id=email_hash_owner,
        email=email,
        name="Nguyễn Kiệt",
        role="lawyer",
        is_authenticated=True,
    )
    other_oauth = AuthUser(
        id="00000000-1111-2222-3333-444444444444",
        email="other@gmail.com",
        name="Other",
        role="lawyer",
        is_authenticated=True,
    )

    sess_uuid = {"id": "s1", "owner_id": oauth_user.id}
    sess_local = {"id": "s2", "owner_id": email_hash_owner}

    # Verified OAuth user accesses BOTH UUID sessions and legacy email-hash sessions of their own email
    assert can_access_session(sess_uuid, oauth_user) is True
    assert can_access_session(sess_local, oauth_user) is True
    # Other users cannot access either
    assert can_access_session(sess_uuid, other_oauth) is False
    assert can_access_session(sess_local, other_oauth) is False
    # Unverified X-User-Email fallback cannot access UUID-owned sessions
    assert can_access_session(sess_uuid, local_user) is False
    assert can_access_session(sess_local, local_user) is True
