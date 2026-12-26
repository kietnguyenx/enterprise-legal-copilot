"""Trace-to-Test Regression Suite (Roadmap P2 #5).

Captures production edge cases observed from Langfuse traces, HITL feedback (/api/feedback),
and evaluation benchmarks:
  1. SemanticCache Legal Hard Negatives (0.0% False Cache Hit Rate across party swaps,
     negation flips, clause/article swaps, numeric swaps, polarity swaps & doc isolation).
  2. Vietnamese currency, deadline, dispute forum & ghost-reference edge cases in contradictions.py.
  3. PII Token Vault masking/restoration edge cases (12-digit CCCD vs contract sums/IDs/+84 phones).
  4. MCP Legal Knowledge Server JSON-RPC 2.0 protocol, tools & error handling.
  5. Supabase pgvector store fallback safety & helper determinism.
  6. Legal Citation Verifier expired-statute & low-article statutory detection + contract classifier.
  7. Eval dataset schema & MOJ corpus provenance integrity.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

import src.cache as cache_mod
from src.cache import SemanticCache, _legal_discriminator_signature
from src.contradictions import _parse_vietnamese_integer, detect_internal_contradictions
from src.legal_verifier import classify_contract_document, extract_statutory_citations
from src.mcp_legal_server import handle_jsonrpc_message, search_vietnamese_law
from src.pgvector_store import (
    _article_pk,
    _is_postgres_url,
    _vec_to_pg_literal,
    get_pgvector_status,
    is_pgvector_enabled,
    query_pgvector_cosine,
)
from src.privacy import redact_pii_vault, restore_pii


# ---------------------------------------------------------------------------
# 1. SemanticCache Hard Negatives (Trace-to-Test Regression)
# ---------------------------------------------------------------------------

def _isolated_cache(tmp_path: Path, monkeypatch) -> SemanticCache:
    monkeypatch.setattr(cache_mod, "CACHE_FILE", tmp_path / ".trace_cache.json")
    return SemanticCache(threshold=0.90, max_entries=100)


def test_cache_hard_negative_party_swap_never_collides(tmp_path, monkeypatch):
    cache = _isolated_cache(tmp_path, monkeypatch)
    q_a = "Theo hợp đồng dịch vụ phần mềm này, Bên A có quyền đơn phương chấm dứt hợp đồng trước thời hạn và yêu cầu bồi thường không?"
    q_b = "Theo hợp đồng dịch vụ phần mềm này, Bên B có quyền đơn phương chấm dứt hợp đồng trước thời hạn và yêu cầu bồi thường không?"
    cache.set(q_a, "Trả lời dành riêng cho Bên A.", doc_context_hash="doc_1")

    assert cache.get(q_a, doc_context_hash="doc_1") is not None
    assert cache.get(q_b, doc_context_hash="doc_1") is None


def test_cache_hard_negative_lessor_vs_lessee_and_buyer_vs_seller(tmp_path, monkeypatch):
    cache = _isolated_cache(tmp_path, monkeypatch)
    q_lessee = "Bên thuê có được phép cho thuê lại mặt bằng văn phòng cho bên thứ ba theo điều khoản hợp đồng hiện tại hay không?"
    q_lessor = "Bên cho thuê có được phép cho thuê lại mặt bằng văn phòng cho bên thứ ba theo điều khoản hợp đồng hiện tại hay không?"
    cache.set(q_lessee, "Phải có văn bản đồng ý của Bên cho thuê.", doc_context_hash="lease_1")
    assert cache.get(q_lessor, doc_context_hash="lease_1") is None

    q_buyer = "Bên mua có quyền tạm ngừng thanh toán tiền hàng khi phát hiện hàng hóa đang bị tranh chấp quyền sở hữu không?"
    q_seller = "Bên bán có quyền tạm ngừng thanh toán tiền hàng khi phát hiện hàng hóa đang bị tranh chấp quyền sở hữu không?"
    cache.set(q_buyer, "Theo Điều 51 LTM 2005, Bên mua có quyền tạm ngừng.", doc_context_hash="sale_1")
    assert cache.get(q_seller, doc_context_hash="sale_1") is None


def test_cache_hard_negative_negation_flip_vs_trailing_question_particle(tmp_path, monkeypatch):
    cache = _isolated_cache(tmp_path, monkeypatch)
    q_pos = "Bên thuê có được phép cho thuê lại mặt bằng văn phòng cho bên thứ ba theo điều khoản hợp đồng hiện tại hay không?"
    q_pos_variant = "Bên thuê có được phép cho thuê lại mặt bằng văn phòng cho bên thứ ba theo điều khoản hợp đồng hiện tại không?"
    q_neg = "Bên thuê không được phép cho thuê lại mặt bằng văn phòng cho bên thứ ba theo điều khoản hợp đồng hiện tại hay không?"
    cache.set(q_pos, "Được phép nếu có sự đồng ý bằng văn bản.", doc_context_hash="lease_2")

    # Near-duplicate dropping "hay" must still hit; internal negation "không được phép" must miss
    assert cache.get(q_pos_variant, doc_context_hash="lease_2") is not None
    assert cache.get(q_neg, doc_context_hash="lease_2") is None


def test_cache_hard_negative_clause_number_percent_and_original_vs_copy(tmp_path, monkeypatch):
    cache = _isolated_cache(tmp_path, monkeypatch)
    cache.set("Điều 5 quy định cơ quan giải quyết tranh chấp như thế nào?", "TAND có thẩm quyền.", doc_context_hash="d1")
    assert cache.get("Điều 8 quy định cơ quan giải quyết tranh chấp như thế nào?", doc_context_hash="d1") is None

    cache.set("Mức phạt vi phạm 8% giá trị hợp đồng có hợp pháp không?", "Hợp pháp theo Điều 301 LTM.", doc_context_hash="d1")
    assert cache.get("Mức phạt vi phạm 25% giá trị hợp đồng có hợp pháp không?", doc_context_hash="d1") is None

    cache.set(
        "Trong hợp đồng lao động, công ty giữ bản gốc bằng đại học của nhân viên có vi phạm pháp luật không?",
        "Vi phạm Điều 17 BLLĐ 2019.",
        doc_context_hash="d1",
    )
    assert (
        cache.get(
            "Trong hợp đồng lao động, công ty giữ bản sao bằng đại học của nhân viên có vi phạm pháp luật không?",
            doc_context_hash="d1",
        )
        is None
    )


def test_cache_hard_negative_cross_document_isolation(tmp_path, monkeypatch):
    cache = _isolated_cache(tmp_path, monkeypatch)
    q = "Mức phạt vi phạm tối đa trong hợp đồng này là bao nhiêu?"
    cache.set(q, "Hợp đồng A quy định phạt 8%.", doc_context_hash="hash_contract_a")
    assert cache.get(q, doc_context_hash="hash_contract_b") is None
    assert cache.get(q, doc_context_hash="") is None


def test_cache_discriminator_signature_handles_legacy_entries_without_sig(tmp_path, monkeypatch):
    cache = _isolated_cache(tmp_path, monkeypatch)
    # Simulate a legacy on-disk entry created before legal_sig was introduced
    q_orig = "Theo hợp đồng này Bên A có quyền đơn phương chấm dứt hợp đồng không?"
    cache.entries.append({
        "question": q_orig,
        "vector": cache_mod._to_tf_vector(cache_mod._tokenize(q_orig)),
        "answer": "Legacy answer for Party A",
        "doc_hash": "legacy_doc",
        "timestamp": 1.0,
    })
    assert cache.get("Theo hợp đồng này Bên B có quyền đơn phương chấm dứt hợp đồng không?", doc_context_hash="legacy_doc") is None
    assert _legal_discriminator_signature("Bên A")["parties"] == ["ben_a"]


def test_eval_cache_benchmark_passes_zero_false_hits():
    from scripts.eval_cache import run_cache_benchmark

    report = run_cache_benchmark()
    assert report["passed"] is True
    assert report["false_cache_hit_rate_pct"] == 0.0
    assert report["cache_hit_rate_pct"] >= 90.0
    assert report["latency_p95_ms"] < 50.0


# ---------------------------------------------------------------------------
# 2. Vietnamese Currency, Deadline, Forum & Ghost-Ref Edge Cases
# ---------------------------------------------------------------------------

def test_vietnamese_integer_parser_handles_complex_financial_phrases():
    assert _parse_vietnamese_integer("một tỷ hai trăm năm mươi triệu") == 1_250_000_000
    assert _parse_vietnamese_integer("bốn trăm linh năm triệu") == 405_000_000
    assert _parse_vietnamese_integer("hai mươi tư triệu năm trăm nghìn") == 24_500_000
    assert _parse_vietnamese_integer("ba trăm mười lăm nghìn") == 315_000
    assert _parse_vietnamese_integer("không hợp lệ xyz") is None


def test_contradictions_no_false_positive_when_digits_match_words_with_commas_or_dots():
    text = (
        "Điều 2: Giá trị hợp đồng\n"
        "Tổng giá trị hợp đồng là 1,250,000,000 VNĐ (Bằng chữ: Một tỷ hai trăm năm mươi triệu đồng).\n"
        "Tiền đặt cọc là 250.000.000 đồng (Bằng chữ: Hai trăm năm mươi triệu đồng)."
    )
    findings = detect_internal_contradictions(text)
    assert not any(f["type"] == "amount_mismatch" for f in findings)


def test_contradictions_catches_billion_vs_million_currency_typo():
    text = "Điều 2\nGiá trị hợp đồng: 1.500.000.000 VNĐ (Bằng chữ: Một trăm năm mươi triệu đồng)."
    findings = detect_internal_contradictions(text)
    mismatches = [f for f in findings if f["type"] == "amount_mismatch"]
    assert len(mismatches) == 1
    assert mismatches[0]["severity"] == "high"


def test_contradictions_catches_viac_and_hcmc_court_parallel_forum():
    text = (
        "Điều 9\nTranh chấp được giải quyết tại Trung tâm Trọng tài Quốc tế Việt Nam (VIAC).\n"
        "Điều 10\nCác bên đồng ý đưa tranh chấp ra Tòa án nhân dân TP.HCM."
    )
    findings = detect_internal_contradictions(text)
    assert any(f["type"] == "dispute_forum_mismatch" for f in findings)


def test_contradictions_catches_ghost_reference_to_nonexistent_article_and_paragraph():
    text = (
        "Điều 1\n1. Phạm vi công việc.\n2. Thời hạn thực hiện.\n"
        "Điều 2\nVi phạm Khoản 5 Điều 1 hoặc Khoản 1 Điều 99 sẽ bị chấm dứt."
    )
    ghosts = [f for f in detect_internal_contradictions(text) if f["type"] == "ghost_reference"]
    assert len(ghosts) == 2


# ---------------------------------------------------------------------------
# 3. PII Vault Masking & Restoration Edge Cases
# ---------------------------------------------------------------------------

def test_pii_vault_masks_vietnamese_phone_variants_and_roundtrips_cleanly():
    raw = (
        "Đại diện Bên A: SĐT +84912345678, dự phòng 0988.123.456 và 0909-111-222. "
        "Email: legal.team@enterprise.vn. CCCD: 079203004512. "
        "STK: 19034567890123. Giá trị hợp đồng: 150000000000 VNĐ và 500000000 đồng."
    )
    redacted, counts, vault = redact_pii_vault(raw)
    assert "+84912345678" not in redacted
    assert "0988.123.456" not in redacted
    assert "0909-111-222" not in redacted
    assert "legal.team@enterprise.vn" not in redacted
    assert "079203004512" not in redacted
    assert "19034567890123" not in redacted
    # Monetary values with VND/đồng must stay intact for legal risk calculation
    assert "150000000000 VNĐ" in redacted
    assert "500000000 đồng" in redacted
    assert counts["phone"] == 3
    assert counts["email"] == 1
    assert counts["id"] == 1
    assert counts["bank"] == 1
    # Exact lossless restoration on export
    assert restore_pii(redacted, vault) == raw


def test_pii_vault_deduplicates_repeated_cccd_and_preserves_9_digit_sum():
    raw = "CCCD lần 1: 079203001234. CCCD lần 2: 079203001234. Đặt cọc 250000000 VND."
    redacted, counts, vault = redact_pii_vault(raw)
    assert redacted.count("[ID_01]") == 2
    assert "[ID_02]" not in redacted
    assert "250000000 VND" in redacted
    assert vault == {"[ID_01]": "079203001234"}
    assert restore_pii(redacted, vault) == raw


# ---------------------------------------------------------------------------
# 4. MCP Legal Knowledge Base Server Protocol & Edge Cases
# ---------------------------------------------------------------------------

def test_mcp_server_ping_notification_and_unknown_methods():
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "id": 10, "method": "ping"}) == {
        "jsonrpc": "2.0",
        "id": 10,
        "result": {},
    }
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    unknown_method = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 11, "method": "resources/read"})
    assert unknown_method["error"]["code"] == -32601

    unknown_tool = handle_jsonrpc_message(
        {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "drop_table", "arguments": {}}}
    )
    assert unknown_tool["error"]["code"] == -32601


def test_mcp_server_search_empty_query_and_topk_clamping():
    empty = search_vietnamese_law("   ", top_k=5)
    assert empty == {"query": "", "count": 0, "results": []}

    clamped = search_vietnamese_law("phạt vi phạm thương mại 8%", top_k=999)
    assert 1 <= clamped["count"] <= 20


# ---------------------------------------------------------------------------
# 5. Supabase pgvector Store Fallback & Deterministic Helpers
# ---------------------------------------------------------------------------

def test_pgvector_url_detection_and_disabled_fallback(monkeypatch):
    assert _is_postgres_url("postgresql+asyncpg://u:p@host:5432/db") is True
    assert _is_postgres_url("postgres://u:p@host:5432/db") is True
    assert _is_postgres_url("sqlite+aiosqlite:///./securedoc.db") is False

    monkeypatch.setenv("PGVECTOR_ENABLED", "false")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://u:p@host:5432/db")
    assert is_pgvector_enabled() is False
    assert query_pgvector_cosine(np.zeros(4, dtype=np.float32), top_k=5) == []

    status = asyncio.run(get_pgvector_status())
    assert status["enabled"] is False
    assert status["mode"] == "in-memory-hybrid"


def test_pgvector_enabled_with_unreachable_db_falls_back_gracefully(monkeypatch):
    monkeypatch.setenv("PGVECTOR_ENABLED", "true")
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///./not_postgres.db")
    # Even when flag is true, non-Postgres URL must stay safely disabled
    assert is_pgvector_enabled() is False

    lit = _vec_to_pg_literal(np.array([0.1, -0.25, 1.0], dtype=np.float32))
    assert lit.startswith("[") and lit.endswith("]") and "," in lit
    pk1 = _article_pk({"law_name": "Luật Thương mại 2005", "article": "Điều 301", "title": "Mức phạt"})
    pk2 = _article_pk({"law_name": "Luật Thương mại 2005", "article": "Điều 301", "title": "Mức phạt"})
    assert pk1 == pk2 and len(pk1) == 24


# ---------------------------------------------------------------------------
# 6. Legal Verifier Statutory Citation & Document Classifier Edge Cases
# ---------------------------------------------------------------------------

def test_verifier_catches_expired_decree_and_low_article_ungrounded_citations():
    corpus = (
        "Vi phạm Điều 17 Bộ luật Lao động 2019 về giữ bằng gốc và trái Điều 13 Nghị định 13/2023/NĐ-CP "
        "cũng như Điều 301 Luật Thương mại 2005."
    )
    verified, ungrounded = extract_statutory_citations(
        corpus,
        extracted_nums={"1", "2", "3", "4", "5"},
        rag_article_nums={"17", "301"},
    )
    assert verified == ["Điều 17", "Điều 301"]
    assert "Điều 13" in ungrounded
    assert any("13/2023" in u for u in ungrounded)


def test_contract_classifier_distinguishes_contract_from_academic_report():
    academic_report = (
        "BÁO CÁO ĐỒ ÁN TỐT NGHIỆP\n"
        "Sinh viên thực hiện: Nguyễn Văn A\n"
        "Giảng viên hướng dẫn: TS. Trần Văn B\n"
        "Lời cảm ơn\nChương 1: Tổng quan đề tài\nChương 2: Thiết kế hệ thống\nTài liệu tham khảo"
    )
    contract_doc = (
        "HỢP ĐỒNG CUNG ỨNG DỊCH VỤ\n"
        "Bên A và Bên B thỏa thuận các điều khoản sau:\n"
        "Điều 1: Phạm vi dịch vụ và quyền và nghĩa vụ.\n"
        "Điều 2: Nghĩa vụ thanh toán và phạt vi phạm 8%.\n"
        "Điều 3: Giải quyết tranh chấp và hiệu lực hợp đồng."
    )
    assert classify_contract_document(academic_report, "BaoCaoIoT.docx")["is_contract"] is False
    assert classify_contract_document(contract_doc, "HD_DichVu.docx")["is_contract"] is True


# ---------------------------------------------------------------------------
# 7. Paraphrased Eval Dataset Integrity Gate
# ---------------------------------------------------------------------------

def test_paraphrased_eval_dataset_v1_schema_and_moj_provenance():
    from scripts.eval_rag import _relevant, _validate_dataset
    from src.legal_kb import get_rag_engine

    ds_path = Path(__file__).resolve().parent.parent / "data" / "eval" / "legal_qa_eval_v1.json"
    assert ds_path.exists(), "data/eval/legal_qa_eval_v1.json must exist"
    raw = json.loads(ds_path.read_text(encoding="utf-8"))
    questions, contracts = _validate_dataset(raw, require_full=False)
    assert len(questions) >= 40
    assert len(contracts) >= 10

    engine = get_rag_engine()
    for _, expected_article, expected_law in questions:
        assert any(_relevant(doc, expected_article, expected_law) for doc in engine.documents), (
            f"Ground-truth label missing from MOJ corpus: {expected_law} {expected_article}"
        )
