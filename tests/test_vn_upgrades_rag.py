"""Unit and benchmark tests for Vietnamese Legal RAG upgrades and RemoteHFReranker."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import httpx
import numpy as np
import pytest

from scripts.eval_rag import SMOKE_SET, _metrics, _relevant
from src.legal_kb import (
    CohereReranker,
    JinaReranker,
    LegalRAGEngine,
    RemoteHFReranker,
    _expand_legal_acronyms,
    _fold_vi_accents,
    get_rag_engine,
)


def test_vietnamese_legal_acronym_expansion_and_no_corruption():
    cases = [
        ("Mức phạt theo LTM", "luật thương mại"),
        ("Thời hạn thử việc BLLĐ", "bộ luật lao động"),
        ("Thoi han thu viec BLLD", "bộ luật lao động"),
        ("Giới hạn lãi suất BLDS 2015", "bộ luật dân sự"),
        ("Thẩm quyền HĐQT và ĐHĐCĐ theo LDN", "hội đồng quản trị"),
        ("Thẩm quyền HDQT và DHDCD theo LDN", "đại hội đồng cổ đông"),
        ("Bảo hộ phần mềm theo LSHTT", "luật sở hữu trí tuệ"),
        ("Tranh chấp SHTT", "luật sở hữu trí tuệ"),
        ("Chuyển DLCN xuyên biên giới", "bảo vệ dữ liệu cá nhân"),
        ("Nghĩa vụ theo BVDLCN", "bảo vệ dữ liệu cá nhân"),
        ("Nghĩa vụ NSDLĐ khi ký HĐLĐ", "người sử dụng lao động"),
        ("Nghia vu NSDLD khi ky HDLD", "hợp đồng lao động"),
        ("Quyền của NLĐ và NLD", "người lao động"),
        ("Vi phạm HĐMB và HĐDV", "hợp đồng mua bán"),
        ("Vi pham HDMB va HDDV", "hợp đồng dịch vụ"),
        ("BTTH do vi phạm hợp đồng", "bồi thường thiệt hại"),
        ("Miễn trách nhiệm do BKK", "bất khả kháng"),
        ("Theo NĐ 356/2025/NĐ-CP", "nghị định"),
        ("Theo ND 356", "nghị định"),
        ("Hướng dẫn tại TT-BTC mới", "thông tư"),
        ("Thông tư 01/2024/TT-NHNN", "thông tư"),
    ]
    for query, expected_phrase in cases:
        expanded = _expand_legal_acronyms(query)
        assert expected_phrase in expanded, f"Expected '{expected_phrase}' in '{expanded}' for '{query}'"

    # Anti-corruption: unrelated words and bare 'tt' must NEVER be expanded
    safe_inputs = [
        "Hợp đồng cung ứng phần mềm và thanh toán",
        "tt sản phẩm và chất lượng hàng hóa",
        "standard second brand bolds multi httpx attorney pattern",
        "Nội dung thanh toán tiền hàng",
    ]
    for text in safe_inputs:
        expanded = _expand_legal_acronyms(text)
        assert "thông tư" not in expanded, f"Unexpected 'thông tư' expansion for '{text}'"
        assert "nghị định" not in expanded, f"Unexpected 'nghị định' expansion for '{text}'"
        assert "bộ luật" not in expanded, f"Unexpected 'bộ luật' expansion for '{text}'"
        assert "luật thương mại" not in expanded, f"Unexpected 'luật thương mại' expansion for '{text}'"


def test_acronym_queries_retrieve_correct_moj_articles():
    engine = get_rag_engine()

    # 1. Mức phạt theo LTM -> Điều 301 Luật Thương mại 2005
    hits_ltm = engine._bm25_search("Mức phạt theo LTM", top_k=5)
    assert hits_ltm
    assert _relevant(hits_ltm[0], "Điều 301", "Luật Thương mại 2005"), hits_ltm[:3]

    # 2. Thời hạn thử việc BLLĐ -> Bộ luật Lao động 2019 (Điều 25 in Top-5, all Top-3 are BLLĐ)
    hits_blld = engine._bm25_search("Thời hạn thử việc BLLĐ", top_k=5)
    assert hits_blld
    assert all("Bộ luật Lao động" in str(h.get("law_name", "")) for h in hits_blld[:3]), hits_blld[:3]
    assert any(_relevant(h, "Điều 25", "Bộ luật Lao động 2019") for h in hits_blld), hits_blld

    # 3. Giới hạn lãi suất BLDS -> Điều 468 Bộ luật Dân sự 2015
    hits_blds = engine._bm25_search("Giới hạn lãi suất BLDS", top_k=5)
    assert hits_blds
    assert _relevant(hits_blds[0], "Điều 468", "Bộ luật Dân sự 2015"), hits_blds[:3]

    # 4. Nghĩa vụ NSDLĐ khi ký HĐLĐ -> Bộ luật Lao động 2019 dominates Top-5
    hits_hdld = engine._bm25_search("Nghĩa vụ NSDLĐ khi ký HĐLĐ", top_k=5)
    assert hits_hdld
    assert all("Bộ luật Lao động" in str(h.get("law_name", "")) for h in hits_hdld[:5]), hits_hdld[:5]

    # 5. Chuyển DLCN xuyên biên giới -> Luật BVDLCN Điều 20 / NĐ 356 Điều 17 in Top-3
    hits_dlcn = engine._bm25_search("Chuyển DLCN xuyên biên giới", top_k=5)
    assert hits_dlcn
    assert any(
        _relevant(h, "Điều 20|Điều 17", "Luật Bảo vệ dữ liệu cá nhân 2025|Nghị định 356/2025")
        for h in hits_dlcn[:3]
    ), hits_dlcn[:3]

    # 6. BTTH do vi phạm hợp đồng -> Điều 302 LTM (or BLDS 419/360) at Top-1
    hits_btth = engine._bm25_search("BTTH do vi phạm hợp đồng", top_k=5)
    assert hits_btth
    assert _relevant(hits_btth[0], "Điều 302|Điều 419|Điều 360"), hits_btth[:3]


def test_diacritic_free_folding_and_unaccented_queries():
    assert _fold_vi_accents("Đơn phương chấm dứt hợp đồng lao động") == "don phuong cham dut hop dong lao dong"
    assert _fold_vi_accents("Điều 301 Luật Thương mại: phạt vi phạm tối đa 8%") == "dieu 301 luat thuong mai: phat vi pham toi da 8%"
    assert _fold_vi_accents("Thoả thuận huỷ bỏ") == _fold_vi_accents("Thỏa thuận hủy bỏ")
    # Closed syllables (hoàn, toàn, khoản) must never be corrupted by open-syllable orthography normalization
    norm_tokens = set(LegalRAGEngine._tokens("Hoàn cảnh thay đổi cơ bản toàn bộ khoản 1 thỏa thuận huỷ bỏ"))
    assert {"hoàn", "toàn", "khoản", "thỏa", "hủy", "hoàn_cảnh_thay_đổi", "hủy_bỏ"} <= norm_tokens

    engine = get_rag_engine()
    unaccented_cases = [
        ("phat vi pham toi da 8%", "Điều 301", "Luật Thương mại 2005"),
        ("phat vi pham 8%", "Điều 301", "Luật Thương mại 2005"),
        ("giu bang goc cua nhan vien", "Điều 17", "Bộ luật Lao động 2019"),
        ("giu bang goc nhan vien", "Điều 17", "Bộ luật Lao động 2019"),
        ("lai suat vay toi da 20%", "Điều 468", "Bộ luật Dân sự 2015"),
        ("lai suat vay 20%", "Điều 468", "Bộ luật Dân sự 2015"),
        ("thoi hieu khoi kien tranh chap thuong mai", "Điều 319", "Luật Thương mại 2005"),
        ("thoi hieu khoi kien thuong mai", "Điều 319", "Luật Thương mại 2005"),
        ("su dong y cua chu the du lieu ca nhan", "Điều 9", "Luật Bảo vệ dữ liệu cá nhân 2025"),
        ("chuyen du lieu ca nhan ra nuoc ngoai", "Điều 20|Điều 17", "Luật Bảo vệ dữ liệu cá nhân 2025|Nghị định 356/2025"),
    ]
    for query, exp_art, exp_law in unaccented_cases:
        hits = engine._bm25_search(query, top_k=3)
        assert hits, f"No BM25 hits for unaccented query: {query}"
        assert any(_relevant(h, exp_art, exp_law) for h in hits[:3]), (
            f"Expected {exp_law} {exp_art} in Top-3 for '{query}', got "
            f"{[(h.get('law_name'), h.get('article')) for h in hits[:3]]}"
        )

    # Mixed accented + unaccented queries must also retrieve accurately
    mixed_hits = engine._bm25_search("phat vi pham tối đa 8%", top_k=3)
    assert any(_relevant(h, "Điều 301", "Luật Thương mại 2005") for h in mixed_hits[:3]), mixed_hits[:3]


def test_compound_legal_phrase_tokenization():
    sample_text = (
        "Phạt vi phạm, bồi thường thiệt hại, đơn phương chấm dứt, bất khả kháng, "
        "dữ liệu cá nhân nhạy cảm, xuyên biên giới, lãi suất, thử việc, bảo mật, "
        "sở hữu trí tuệ, thời hiệu khởi kiện, vô hiệu, đặt cọc, chậm thanh toán, "
        "đại diện pháp luật, người lao động, người sử dụng lao động, hợp đồng lao động, "
        "kỷ luật lao động, sa thải, khấu trừ, làm thêm giờ, chuyển nhượng, bản quyền, "
        "chương trình máy tính, người có liên quan, hoàn cảnh thay đổi, tạm ngừng, "
        "đình chỉ, huỷ bỏ, bằng gốc, bản chính, bảo lãnh, thế chấp, cầm cố."
    )
    tokens = set(LegalRAGEngine._tokens(sample_text))
    expected_compounds = {
        "phạt_vi_phạm",
        "bồi_thường_thiệt_hại",
        "đơn_phương_chấm_dứt",
        "bất_khả_kháng",
        "dữ_liệu_cá_nhân",
        "nhạy_cảm",
        "xuyên_biên_giới",
        "lãi_suất",
        "thử_việc",
        "bảo_mật",
        "sở_hữu_trí_tuệ",
        "thời_hiệu_khởi_kiện",
        "vô_hiệu",
        "đặt_cọc",
        "chậm_thanh_toán",
        "đại_diện_pháp_luật",
        "người_lao_động",
        "người_sử_dụng_lao_động",
        "hợp_đồng_lao_động",
        "kỷ_luật_lao_động",
        "sa_thải",
        "khấu_trừ",
        "làm_thêm_giờ",
        "chuyển_nhượng",
        "bản_quyền",
        "chương_trình_máy_tính",
        "người_có_liên_quan",
        "hoàn_cảnh_thay_đổi",
        "tạm_ngừng",
        "đình_chỉ",
        "hủy_bỏ",
        "bằng_gốc",
        "bản_chính",
        "bảo_lãnh",
        "thế_chấp",
        "cầm_cố",
    }
    missing = expected_compounds - tokens
    assert not missing, f"Missing compound tokens: {missing}"

    folded_tokens = set(LegalRAGEngine._folded_tokens("phat vi pham thoi hieu khoi kien du lieu ca nhan"))
    assert {"phat_vi_pham", "thoi_hieu_khoi_kien", "du_lieu_ca_nhan"} <= folded_tokens

    # Compound phrase match must outrank scattered single-syllable overlap
    probe = LegalRAGEngine.__new__(LegalRAGEngine)
    probe.documents = [
        {
            "law_id": "scattered",
            "law_name": "Luật Mẫu",
            "article": "Điều 1",
            "title": "Quy định chung",
            "content": "Quy định phạt hành chính trong phạm vi quản lý hành vi của tổ chức.",
        },
        {
            "law_id": "exact_compound",
            "law_name": "Luật Mẫu",
            "article": "Điều 2",
            "title": "Chế tài hợp đồng",
            "content": "Mức phạt vi phạm nghĩa vụ hợp đồng do các bên thỏa thuận.",
        },
    ]
    probe._build_bm25_index()
    ranked = probe._bm25_search("phạt vi phạm", top_k=2)
    assert ranked and ranked[0]["law_id"] == "exact_compound"


def test_bm25_eval_dataset_recall_improvement_and_latency():
    engine = get_rag_engine()
    eval_path = Path(__file__).resolve().parent.parent / "data" / "eval" / "legal_qa_eval_v1.json"
    raw = json.loads(eval_path.read_text(encoding="utf-8"))
    questions = raw["questions"]
    assert len(questions) == 50

    rankings = []
    expected = []
    latencies_ms = []
    for item in questions:
        t0 = time.perf_counter()
        hits = engine._bm25_search(item["question"], top_k=20)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        rankings.append(hits)
        expected.append((item["expected_article"], item.get("expected_law")))

    metrics = _metrics(rankings, expected)
    latencies_sorted = sorted(latencies_ms)
    p95_ms = latencies_sorted[min(len(latencies_sorted) - 1, math.ceil(0.95 * len(latencies_sorted)) - 1)]

    # Must strictly improve over baseline (62% R@3 / 72% R@5 / 0.525 MRR@5) and stay fast
    assert metrics["recall_at_3"] >= 0.70, metrics
    assert metrics["recall_at_5"] >= 0.80, metrics
    assert metrics["mrr_at_5"] >= 0.62, metrics
    assert p95_ms < 15.0, f"BM25 p95 latency too slow: {p95_ms:.2f}ms"

    # Accented SMOKE_SET must NOT regress
    smoke_rankings = [engine._bm25_search(q, top_k=20) for q, _ in SMOKE_SET]
    smoke_metrics = _metrics(smoke_rankings, [ans for _, ans in SMOKE_SET])
    assert smoke_metrics["recall_at_3"] >= 0.90, smoke_metrics
    assert smoke_metrics["recall_at_5"] >= 0.90, smoke_metrics


def test_remote_hf_reranker_activation_gates(monkeypatch):
    def _fresh_engine():
        eng = LegalRAGEngine.__new__(LegalRAGEngine)
        eng._reranker = None
        eng._reranker_unavailable = False
        return eng

    # 1. Activated when HF_AI_SERVICE_URL set + HF_RERANKER_ENABLED truthy + LEGAL_RERANKER_MODEL active
    monkeypatch.delenv("JINA_API_KEY", raising=False)
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    monkeypatch.setenv("HF_AI_SERVICE_URL", "https://demo-space.hf.space/")
    monkeypatch.setenv("HF_RERANKER_ENABLED", "true")
    monkeypatch.setenv("HF_AI_SERVICE_TOKEN", "hf_secret_123")
    monkeypatch.delenv("LEGAL_RERANKER_MODEL", raising=False)
    monkeypatch.delenv("HF_RERANKER_TIMEOUT", raising=False)
    r = _fresh_engine()._get_reranker()
    assert isinstance(r, RemoteHFReranker)
    assert r.endpoint == "https://demo-space.hf.space/rerank"
    assert r.token == "hf_secret_123"
    assert r.timeout == 3.5

    # 2. Disabled when LEGAL_RERANKER_MODEL is off / none / disabled
    for disabled_val in ("off", "none", "disabled", "OFF"):
        monkeypatch.setenv("LEGAL_RERANKER_MODEL", disabled_val)
        assert _fresh_engine()._get_reranker() is None

    # 3. Not activated when HF_RERANKER_ENABLED is false
    monkeypatch.setenv("LEGAL_RERANKER_MODEL", "itdainb/vietnamese-cross-encoder")
    monkeypatch.setenv("HF_RERANKER_ENABLED", "false")
    eng = _fresh_engine()
    # Local sentence_transformers isn't required; ensure RemoteHFReranker is NOT instantiated
    reranker = eng._get_reranker()
    assert not isinstance(reranker, RemoteHFReranker)

    # 4. Not activated when HF_AI_SERVICE_URL is empty
    monkeypatch.setenv("HF_RERANKER_ENABLED", "true")
    monkeypatch.setenv("HF_AI_SERVICE_URL", "")
    reranker2 = _fresh_engine()._get_reranker()
    assert not isinstance(reranker2, RemoteHFReranker)


def test_remote_hf_reranker_happy_path_and_contract():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "method": request.method,
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(
            200,
            json={
                "model": "AITeamVN/Vietnamese_Reranker",
                "scores": [0.18, 0.94, 0.55],
                "ranked_indices": [1, 2, 0],
            },
        )

    reranker = RemoteHFReranker(
        service_url="https://securedoc-nlp.hf.space/",
        token="tok_abc_999",
        timeout=3.5,
        transport=httpx.MockTransport(handler),
    )
    candidates = [
        {"law_id": "doc_a", "content": "Nội dung A", "rrf_score": 0.15},
        {"law_id": "doc_b", "content": "Nội dung B chuẩn nhất", "rrf_score": 0.12},
        {"law_id": "doc_c", "content": "Nội dung C", "rrf_score": 0.10},
    ]
    reranked = LegalRAGEngine._rerank_candidates("mức phạt vi phạm 8%", candidates, reranker)

    assert len(captured) == 1
    assert captured[0]["method"] == "POST"
    assert captured[0]["url"] == "https://securedoc-nlp.hf.space/rerank"
    assert captured[0]["auth"] == "Bearer tok_abc_999"
    assert captured[0]["body"] == {
        "query": "mức phạt vi phạm 8%",
        "documents": ["Nội dung A", "Nội dung B chuẩn nhất", "Nội dung C"],
    }
    assert [c["law_id"] for c in reranked] == ["doc_b", "doc_c", "doc_a"]
    assert reranked[0]["reranker_score"] == pytest.approx(0.94)


def test_remote_hf_reranker_timeout_http_500_and_malformed_json_fallback():
    candidates = [
        {"law_id": "first_rrf", "content": "Điều 301", "rrf_score": 0.20},
        {"law_id": "second_rrf", "content": "Điều 418", "rrf_score": 0.15},
    ]

    # 1. Timeout fallback -> original RRF order preserved
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("HF Space cold start timed out")

    r_timeout = RemoteHFReranker("https://slow.hf.space", timeout=3.5, transport=httpx.MockTransport(timeout_handler))
    assert LegalRAGEngine._rerank_candidates("phạt vi phạm", candidates, r_timeout) == candidates

    # 2. HTTP 500 fallback -> original RRF order preserved
    def server_err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"detail": "Internal error"})

    r_500 = RemoteHFReranker("https://err.hf.space", timeout=3.5, transport=httpx.MockTransport(server_err_handler))
    assert LegalRAGEngine._rerank_candidates("phạt vi phạm", candidates, r_500) == candidates

    # 3. Malformed JSON / wrong scores length / NaN fallback
    for bad_resp in (
        httpx.Response(200, content=b"not-json{{{"),
        httpx.Response(200, json={"scores": [0.9]}),  # length mismatch
        httpx.Response(200, json={"ranked_indices": [0, 1]}),  # missing scores
        httpx.Response(200, json={"scores": [True, False]}),  # bool values rejected
        httpx.Response(200, content=b'{"scores": [0.5, NaN]}', headers={"content-type": "application/json"}),  # non-finite
    ):
        r_bad = RemoteHFReranker(
            "https://bad.hf.space",
            timeout=3.5,
            transport=httpx.MockTransport(lambda req, _resp=bad_resp: _resp),
        )
        assert LegalRAGEngine._rerank_candidates("phạt vi phạm", candidates, r_bad) == candidates


def test_validate_candidate_index_and_new_probe_compatibility(tmp_path):
    # 1. Bare __new__ probe without any _bm25_* attributes must NOT raise AttributeError
    bare_probe = LegalRAGEngine.__new__(LegalRAGEngine)
    bare_probe.laws_dir = tmp_path
    bare_probe.documents = [
        {
            "law_id": "LTM_301",
            "law_name": "Luật Thương mại 2005",
            "article": "Điều 301",
            "title": "Mức phạt vi phạm",
            "content": "Mức phạt vi phạm nghĩa vụ hợp đồng không quá 8% giá trị phần nghĩa vụ bị vi phạm.",
            "reviewed_by_moj": True,
            "eff_status": "Còn hiệu lực",
            "source_url": "https://vbpl.vn/van-ban/chi-tiet/van-ban--26117",
        },
        {
            "law_id": "BLLD_17",
            "law_name": "Bộ luật Lao động 2019",
            "article": "Điều 17",
            "title": "Hành vi người sử dụng lao động không được làm",
            "content": "Giữ bản chính giấy tờ tùy thân, văn bằng, chứng chỉ của người lao động.",
            "reviewed_by_moj": True,
            "eff_status": "Còn hiệu lực",
            "source_url": "https://vbpl.vn/van-ban/chi-tiet/van-ban--139543",
        },
    ]
    bare_probe.embeddings = np.ones((2, 8), dtype=np.float32)

    # Calling _bm25_search directly on uninitialized __new__ probe builds index automatically
    hits = bare_probe._bm25_search("giu bang goc nhan vien", top_k=2)
    assert hits and hits[0]["law_id"] == "BLLD_17"

    # Calling validate_candidate_index works seamlessly (internally constructs __new__ probe)
    report = bare_probe.validate_candidate_index(
        bare_probe.documents,
        bare_probe.embeddings,
        strict_moj=True,
        min_recall_at_5=1.0,
        smoke_queries=[
            ("phat vi pham 8% LTM", "301"),
            ("giu bang goc nhan vien", "17"),
        ],
    )
    assert report["provenance_verified"] is True
    assert report["moj_articles_checked"] == 2
    assert report["smoke_bm25_recall_at_5"] == 1.0

    # 2. Verify Weighted RRF (wd=3.0, wb=0.35, k=15) invariant is preserved
    bare_probe.embeddings = np.array(
        [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    bare_probe._reranker = None
    bare_probe._reranker_unavailable = True
    bare_probe._embed_single_query = lambda q: np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    # Even if lexical matches LTM_301 at rank 1 (0.35/16) and BLLD_17 at rank 2 (0.35/17 via 'vi'),
    # dense rank 1 on BLLD_17 (3.0/16) dominates under Weighted RRF (wd=3.0, wb=0.35, k=15).
    fused = bare_probe.retrieve_relevant_laws("phạt vi phạm 8%", top_k=2, apply_reranker=False)
    assert fused[0]["law_id"] == "BLLD_17"
    assert fused[0]["relevance_score"] == pytest.approx(3.0 / 16.0 + 0.35 / 17.0, abs=1e-5)
    assert fused[1]["law_id"] == "LTM_301"
    assert fused[1]["relevance_score"] == pytest.approx(3.0 / 17.0 + 0.35 / 16.0, abs=1e-5)


def test_jina_and_cohere_production_cloud_rerankers(monkeypatch):
    def _fresh_engine():
        eng = LegalRAGEngine.__new__(LegalRAGEngine)
        eng._reranker = None
        eng._reranker_unavailable = False
        return eng

    # 1. Priority: Jina > Cohere > HF > Weighted RRF
    monkeypatch.delenv("LEGAL_RERANKER_MODEL", raising=False)
    monkeypatch.setenv("JINA_API_KEY", "jina_live_test_key")
    monkeypatch.setenv("COHERE_API_KEY", "cohere_live_test_key")
    monkeypatch.setenv("HF_AI_SERVICE_URL", "https://demo.hf.space")
    monkeypatch.setenv("HF_RERANKER_ENABLED", "true")

    eng1 = _fresh_engine()
    assert isinstance(eng1._get_reranker(), JinaReranker)
    assert eng1.get_reranker_status()["provider"] == "jina-cloud"

    # When JINA_API_KEY is unset/placeholder -> falls to CohereReranker
    monkeypatch.setenv("JINA_API_KEY", "your_jina_key")
    eng2 = _fresh_engine()
    assert isinstance(eng2._get_reranker(), CohereReranker)
    assert eng2.get_reranker_status()["provider"] == "cohere-cloud"

    # Disabled cleanly when LEGAL_RERANKER_MODEL=off
    monkeypatch.setenv("LEGAL_RERANKER_MODEL", "off")
    eng3 = _fresh_engine()
    assert eng3._get_reranker() is None
    assert eng3.get_reranker_status() == {"enabled": False, "provider": "weighted-rrf", "model": None}

    # 2. Jina API wire contract & out-of-order index re-alignment
    jina_calls: list[dict] = []

    def jina_handler(request: httpx.Request) -> httpx.Response:
        jina_calls.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(
            200,
            json={
                "model": "jina-reranker-v2-base-multilingual",
                "results": [
                    {"index": 2, "relevance_score": 0.96},
                    {"index": 0, "relevance_score": 0.42},
                    {"index": 1, "relevance_score": 0.11},
                ],
            },
        )

    jina = JinaReranker(api_key="jina_live_999", transport=httpx.MockTransport(jina_handler))
    cands = [
        {"law_id": "a", "content": "Điều A", "rrf_score": 0.20},
        {"law_id": "b", "content": "Điều B", "rrf_score": 0.18},
        {"law_id": "c", "content": "Điều C chuẩn nhất", "rrf_score": 0.12},
    ]
    out_jina = LegalRAGEngine._rerank_candidates("mức phạt vi phạm 8%", cands, jina)
    assert jina_calls[0]["url"] == "https://api.jina.ai/v1/rerank"
    assert jina_calls[0]["auth"] == "Bearer jina_live_999"
    assert jina_calls[0]["body"]["return_documents"] is False
    assert [x["law_id"] for x in out_jina] == ["c", "a", "b"]

    # 3. Cohere API wire contract + HTTP 429 / timeout silent fallback to RRF
    def cohere_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.cohere.com/v2/rerank"
        assert request.headers.get("authorization") == "Bearer coh_live_888"
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.88},
                    {"index": 0, "relevance_score": 0.35},
                ]
            },
        )

    cohere = CohereReranker(api_key="coh_live_888", transport=httpx.MockTransport(cohere_handler))
    out_coh = LegalRAGEngine._rerank_candidates("thử việc 60 ngày", cands[:2], cohere)
    assert [x["law_id"] for x in out_coh] == ["b", "a"]

    # 429 rate-limit -> graceful fallback preserves RRF order
    jina_429 = JinaReranker(
        api_key="jina_live_999",
        transport=httpx.MockTransport(lambda req: httpx.Response(429, json={"detail": "rate limited"})),
    )
    assert LegalRAGEngine._rerank_candidates("mức phạt", cands, jina_429) == cands


def test_reranker_lru_cache_payload_trim_adaptive_fallback_and_chain():
    # 1. Adaptive Cohere fallback (v5.0-pro 404 -> v4.0-pro 404 -> v3.5 200) + LRU cache hit (0 extra HTTP call)
    seen_models: list[str] = []
    seen_doc_counts: list[int] = []
    seen_max_doc_len: list[int] = []

    def adaptive_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        seen_doc_counts.append(len(body["documents"]))
        seen_max_doc_len.append(max(len(d) for d in body["documents"]))
        if body["model"] in ("rerank-v5.0-pro", "rerank-v4.0-pro"):
            return httpx.Response(404, json={"message": f"model '{body['model']}' not found"})
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": i, "relevance_score": float(len(body["documents"]) - i) / 10.0}
                    for i in range(len(body["documents"]))
                ]
            },
        )

    cohere = CohereReranker(api_key="coh_live_adaptive", transport=httpx.MockTransport(adaptive_handler))
    # 14 candidates with 2,500-char contents -> cloud reranker must trim to Top-10 x 1,200 chars & preserve 4 tail items
    big_cands = [
        {"law_id": f"law_{i}", "content": ("Nội dung điều luật " * 200)[:2500], "rrf_score": 0.2 - i * 0.01}
        for i in range(14)
    ]
    out1 = LegalRAGEngine._rerank_candidates("mức phạt vi phạm 8%", big_cands, cohere, mode="pro")
    assert len(out1) == 14
    assert seen_models == ["rerank-v5.0-pro", "rerank-v4.0-pro", "rerank-v3.5"]
    assert seen_doc_counts[-1] == 10
    assert seen_max_doc_len[-1] <= 1200

    # Identical repeat query hits LRU cache -> 0 new HTTP requests!
    calls_before = len(seen_models)
    out2 = LegalRAGEngine._rerank_candidates("mức phạt vi phạm 8%", big_cands, cohere, mode="pro")
    assert len(seen_models) == calls_before
    assert [x["law_id"] for x in out2] == [x["law_id"] for x in out1]

    # New query skips cached unsupported models -> directly hits rerank-v3.5 in 1 call!
    LegalRAGEngine._rerank_candidates("thử việc tối đa bao lâu", big_cands[:3], cohere, mode="pro")
    assert seen_models[-1] == "rerank-v3.5"
    assert len(seen_models) == calls_before + 1

    # 2. Multi-provider Reranker Failover Chain: Jina 429 -> Cohere 200
    jina_down = JinaReranker(
        api_key="jina_live_down",
        transport=httpx.MockTransport(lambda req: httpx.Response(429, json={"detail": "quota exceeded"})),
        fallback_reranker=cohere,
    )
    out_chain = LegalRAGEngine._rerank_candidates("bảo vệ dữ liệu cá nhân", big_cands[:3], jina_down, mode="fast")
    assert len(out_chain) == 3
    assert "reranker_score" in out_chain[0]


def test_cohere_command_a_provider_streaming_fallback_and_models_api(monkeypatch):
    import src.llm.cohere_provider as coh_mod
    from fastapi.testclient import TestClient
    import server

    coh_mod._UNSUPPORTED_MODELS.clear()
    monkeypatch.setenv("COHERE_API_KEY", "coh_unit_test_key_999")

    # 1. call_cohere: Command A+ (05-2026) 404 -> auto-fallback to Command A (03-2025)
    req_models: list[str] = []

    def chat_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        req_models.append(body["model"])
        if body["model"] == "command-a-plus-05-2026":
            return httpx.Response(404, json={"message": "model not found"})
        if body.get("stream"):
            sse = (
                'data: {"type":"content-delta","delta":{"message":{"content":{"text":"Xin chào "}}}}\n\n'
                'data: {"type":"content-delta","delta":{"message":{"content":{"text":"Việt Nam!"}}}}\n\n'
                'data: {"type":"message-end"}\n\n'
            ).encode("utf-8")
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={"message": {"content": [{"type": "text", "text": '{"risk_score": 72}'}]}},
        )

    transport = httpx.MockTransport(chat_handler)
    res = coh_mod.call_cohere("Thẩm định hợp đồng", model="command-a-plus-05-2026", json_mode=True, transport=transport)
    assert res == '{"risk_score": 72}'
    assert req_models == ["command-a-plus-05-2026", "command-a-03-2025"]

    # 2. stream_cohere yields streamed tokens cleanly
    chunks = list(coh_mod.stream_cohere("Chào bạn", model="command-a-plus-05-2026", transport=transport))
    assert "".join(chunks) == "Xin chào Việt Nam!"

    # 3. /api/models keeps Cohere hidden from UI dropdown (backend-only RAG Reranker & silent failover)
    client = TestClient(server.app)
    models_resp = client.get("/api/models")
    assert models_resp.status_code == 200
    payload = models_resp.json()
    models_list = payload["models"] if isinstance(payload, dict) else payload
    by_id = {m["id"]: m for m in models_list}
    assert "command-a-plus-05-2026" not in by_id
    assert "command-a-03-2025" not in by_id
    assert "gemini-3.5-flash-lite" in by_id

    # Cleanup unsupported cache so no cross-test state leaks
    coh_mod._UNSUPPORTED_MODELS.clear()
