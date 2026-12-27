"""Tests for SecureDoc AI v3.0 Modernization & Output/Token Optimizations:
1. Zero-Pickle Safe .npz Vector Store (allow_pickle=False) & 1536-dim MRL + L2 norm + pgvector HNSW
2. Pydantic v2 Strict Structured Audit Schemas & Gemini response_schema wiring
3. Layout-Aware PyMuPDF PDF Parser (2-column + Markdown tables)
4. Stateful Stream Filter (<think>/<script>), Expired-Statute Chat Guard, & Smart Context Slicing
5. Hardened Multi-Stage Python 3.12 Dockerfile, pyproject.toml, and Alembic Migration Scaffold
"""
import json
from pathlib import Path

import numpy as np

from src import ingestion, legal_kb, pgvector_store
from src.analyzer import _safe_parse_audit_json
from src.guardrails import ThinkTagStreamFilter, clean_llm_output, expired_statute_callout
from src.llm import gemini_provider
from src.prompts.audit_prompts import _compact_chat_history, _select_relevant_context_slices
from src.schemas import ContractAuditSchema, validate_audit_payload
from src.telemetry import infer_provider

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_legal_kb_eliminates_pickle_and_uses_safe_npz_archive(tmp_path):
    source_code = (ROOT_DIR / "src" / "legal_kb.py").read_text(encoding="utf-8")
    assert "import pickle" not in source_code
    assert "pickle.load" not in source_code
    assert legal_kb.EMBEDDING_MODEL in {"gemini-embedding-001", "gemini-embedding-2"}
    assert legal_kb.EMBEDDING_DIM == 1536

    # L2 normalization on Matryoshka vectors
    raw_vecs = np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32)
    normed = legal_kb._l2_normalize_vectors(raw_vecs)
    assert np.allclose(np.linalg.norm(normed, axis=1), [1.0, 1.0], atol=1e-5)

    # Atomic publish + rollback strictly with .npz (allow_pickle=False)
    sample_doc = {
        "law_id": "LTM_301",
        "law_name": "Luật Thương mại 2005",
        "article": "Điều 301",
        "title": "Mức phạt vi phạm",
        "content": "Mức phạt đối với vi phạm nghĩa vụ hợp đồng không quá 8% giá trị phần nghĩa vụ bị vi phạm.",
        "full_text": "Điều 301 Luật Thương mại 2005: Mức phạt vi phạm không quá 8%.",
        "reviewed_by_moj": True,
        "eff_status": "Còn hiệu lực",
    }
    law_file = tmp_path / "sample_law.json"
    law_file.write_text(json.dumps([sample_doc], ensure_ascii=False), encoding="utf-8")

    eng = legal_kb.LegalRAGEngine.__new__(legal_kb.LegalRAGEngine)
    eng.laws_dir = tmp_path
    eng.documents = []
    eng.embeddings = None
    eng._bm25_tfs, eng._bm25_dfs, eng._bm25_avgdl = [], {}, 1.0

    emb1 = legal_kb._l2_normalize_vectors(np.ones((1, 1536), dtype=np.float32))
    m1 = eng.publish_candidate_index([sample_doc], emb1, corpus_hash="hash_v1", smoke_queries=[])
    assert eng.cache_path.name == ".vector_cache.npz"
    assert eng.cache_path.exists()
    assert m1["storage_format"] == "npz-zero-pickle"
    assert m1["embedding_dim"] == 1536

    # Verify archive can be opened with allow_pickle=False
    loaded = legal_kb._load_vector_archive(eng.cache_path)
    assert loaded["hash"] == "hash_v1"
    assert loaded["embeddings"].shape == (1, 1536)

    # Publish v2 and rollback to v1
    emb2 = legal_kb._l2_normalize_vectors(np.full((1, 1536), 2.0, dtype=np.float32))
    m2 = eng.publish_candidate_index([sample_doc], emb2, corpus_hash="hash_v2", smoke_queries=[])
    assert m2["rollback_available"] is True
    assert eng.prev_cache_path.name == ".vector_cache.prev.npz"

    rb = eng.rollback_index()
    assert rb["corpus_hash"] == "hash_v1"
    assert rb["storage_format"] == "npz-zero-pickle"


def test_pgvector_hnsw_index_and_1536_dim_ddl():
    assert pgvector_store.PGVECTOR_DIM == 1536
    assert "vector(1536)" in pgvector_store.PGVECTOR_DDL_SQL
    assert "USING hnsw (embedding vector_cosine_ops)" in pgvector_store.PGVECTOR_DDL_SQL


def test_pydantic_v2_strict_audit_schema_coercion_and_defaults():
    messy_payload = {
        "risk_score": "142.8",
        "risk_level": "rủi ro cao",
        "summary": "Hợp đồng có điều khoản phạt 25% vượt trần Luật Thương mại.",
        "recommendation": "Đàm phán giảm mức phạt về tối đa 8% theo Điều 301 LTM 2005.",
        "risk_counts": {"high": "2", "medium": -3, "low": "abc"},
        "clauses_reviewed": "4",
        "negotiation_scenarios": {
            "aggressive": "Xóa bỏ hoàn toàn điều khoản phạt 25%.",
            "balanced": {"strategy": "Hạ về 8% theo Điều 301 LTM."},
        },
        "clauses": [
            {"ref": "Điều 5", "topic": "Phạt vi phạm", "status": "Cao", "action": "Đề xuất sửa", "note": "Vượt trần 8%"},
            "malformed_non_dict_entry",
        ],
        "notebooklm_studio": {
            "executive_briefing": ["Bên A ký với Bên B"],
            "timeline_milestones": [{"event": "Thanh toán", "deadline": "15 ngày"}, "bad_item"],
        },
    }
    validated = validate_audit_payload(messy_payload)
    assert validated["risk_score"] == 100
    assert validated["risk_level"] == "HIGH RISK"
    assert validated["executive_summary"] == validated["summary"]
    assert validated["risk_counts"] == {"high": 2, "medium": 0, "low": 0}
    assert validated["clauses_reviewed"] == 4
    assert len(validated["clauses"]) == 1
    assert validated["negotiation_scenarios"]["aggressive"]["strategy"] == "Xóa bỏ hoàn toàn điều khoản phạt 25%."
    assert validated["scenarios"]["balanced"] == "Hạ về 8% theo Điều 301 LTM."
    assert len(validated["notebooklm_studio"]["timeline_milestones"]) == 1

    # Broken raw text falls back to strict schema-valid structure
    fallback = _safe_parse_audit_json("<think>broken</think>not json at all", enforce_audit_schema=True)
    assert fallback["risk_score"] == 50
    assert fallback["risk_level"] == "MEDIUM RISK"
    assert isinstance(fallback["clauses"], list)


def test_gemini_gen_config_wires_pydantic_response_schema_and_gemini4():
    cfg = gemini_provider._build_gen_config(
        model_candidate="gemini-3.5-flash-lite",
        json_mode=True,
        response_schema=ContractAuditSchema,
    )
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_schema is ContractAuditSchema

    t_g4 = gemini_provider._preferred_thinking_config("gemini-4-hydrogen")
    assert t_g4 is not None and str(t_g4.thinking_level).lower().endswith("low")


def test_pymupdf_layout_aware_pdf_extraction():
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 60), "HOP DONG DICH VU PHAN MEM SO 2026/HD-DV")
    page.insert_text((50, 95), "Dieu 1. Pham vi cong viec va nghiem thu")
    page.insert_text((320, 95), "Article 1. Scope of Services and Acceptance")
    page.insert_text((50, 130), "Gia tri hop dong: 850.000.000 VND, thanh toan trong 15 ngay.")
    pdf_bytes = doc.tobytes()
    doc.close()

    extracted = ingestion.extract_text_from_pdf(pdf_bytes)
    assert "HOP DONG DICH VU PHAN MEM" in extracted
    assert "Dieu 1. Pham vi cong viec" in extracted
    assert "Article 1. Scope of Services" in extracted
    assert "850.000.000 VND" in extracted


def test_think_tag_stream_filter_output_cleaner_and_token_slicing():
    flt = ThinkTagStreamFilter()
    chunks = ["Chào ", "<scr", "ipt>alert(1)</script>", "bạn: ", "<think>hidden</think>", "Mức phạt \\rightarrow 8\\%"]
    result = "".join(flt.feed(c) for c in chunks) + flt.flush()
    assert result == "Chào bạn: Mức phạt → 8%"

    dirty = "<think>secret</think>NGUYÊN TẮC PHẠM VI & PHẢN HỒI (BẮT BUỘC TUÂN THỦ):<script>x()</script>Áp dụng Nghị định 13/2023/NĐ-CP."
    cleaned = clean_llm_output(dirty, check_expired_statutes=True)
    assert "<think>" not in cleaned
    assert "<script>" not in cleaned
    assert "NGUYÊN TẮC PHẠM VI" not in cleaned
    assert "91/2025/QH15" in cleaned
    assert expired_statute_callout("Nghị định 13/2023/NĐ-CP đã được thay thế bởi Luật 91/2025/QH15.") == ""

    filler = "Nội dung chi tiết quy trình vận hành tiêu chuẩn doanh nghiệp theo phụ lục kỹ thuật. " * 22
    clauses = [f"Điều {i}. Quy định chung mục {i}\n{filler}" for i in range(1, 14)]
    clauses[8] = "Điều 9. Phạt vi phạm và giới hạn trách nhiệm\nMức phạt vi phạm hợp đồng là 25% tổng giá trị hợp đồng."
    long_contract = "HỢP ĐỒNG DỊCH VỤ PHẦN MỀM\nGiữa Bên A và Bên B.\n\n" + "\n\n".join(clauses) + "\n\nĐẠI DIỆN HAI BÊN KÝ TÊN"

    sliced = _select_relevant_context_slices(long_contract, "Phân tích rủi ro Điều 9 về mức phạt vi phạm 25%?")
    assert len(sliced) < len(long_contract) * 0.6
    assert "Điều 9. Phạt vi phạm" in sliced
    assert "25% tổng giá trị hợp đồng" in sliced

    long_history = [{"role": "user" if i % 2 == 0 else "assistant", "type": "text", "content": "A" * 1000} for i in range(10)]
    assert len(_compact_chat_history(long_history)) < 6200

    assert infer_provider("ollama:qwen3.5") == "ollama"
    assert infer_provider("command-a-plus-05-2026") == "cohere"
    assert infer_provider("gemini-3.5-flash-lite") == "gemini"


def test_modern_infra_dockerfile_pyproject_and_alembic_present():
    dockerfile = (ROOT_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim AS builder" in dockerfile
    assert "uv pip install" in dockerfile
    assert "USER appuser" in dockerfile

    pyproject = (ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8")
    assert 'name = "securedoc-ai"' in pyproject
    assert "pymupdf>=1.24.0" in pyproject
    assert "alembic>=1.13.0" in pyproject

    assert (ROOT_DIR / "alembic.ini").exists()
    assert (ROOT_DIR / "migrations" / "env.py").exists()
    assert (ROOT_DIR / "migrations" / "versions" / "0001_initial_schema.py").exists()
