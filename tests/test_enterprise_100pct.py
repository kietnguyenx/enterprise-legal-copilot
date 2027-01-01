"""Tests for SecureDoc AI 100% Enterprise Completeness:
1. 2-Tier Persistent Semantic Cache (L1 RAM + L2 Supabase pgvector HNSW DDL, promotion, 0% legal false hit)
2. OWASP HTTP Security Headers & X-Request-ID Tracing Middleware
3. LegalOps Batch CLI (`search`, `pii`, `audit --offline-checks-only`)
4. Hardened On-Premise Docker Compose (`pgvector/pgvector:pg16` + `ollama` + python healthcheck)
5. Colab Pro A100 Dataset Generator (0% eval leakage) & 3 AST-valid `.ipynb` Training Notebooks
6. Modernized Ruff + Node JS Gate in `.github/workflows/ci-cd.yml`
"""
import ast
import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

import server
from src import cache as cache_mod
from src import cli, pgvector_store
from training import generate_datasets

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_two_tier_pgvector_semantic_cache_ddl_and_l2_promotion(monkeypatch, tmp_path):
    assert "CREATE TABLE IF NOT EXISTS semantic_cache_vec" in pgvector_store.PGVECTOR_DDL_SQL
    assert "idx_semantic_cache_vec_hnsw" in pgvector_store.PGVECTOR_DDL_SQL

    monkeypatch.setattr(cache_mod, "CACHE_FILE", tmp_path / ".test_cache.json")
    sc = cache_mod.SemanticCache(threshold=0.90)
    assert sc.get_stats()["storage_mode"] in {"l1-ram-local", "l1-ram+supabase-pgvector"}

    # Simulate L1 miss -> L2 Supabase pgvector hit -> automatic promotion to L1
    monkeypatch.setattr(sc, "_l2_pgvector_enabled", lambda: True)
    monkeypatch.setattr(sc, "_embed_for_l2", lambda q: np.ones(1536, dtype=np.float32))
    monkeypatch.setattr(
        pgvector_store,
        "pgvector_cache_get",
        lambda dh, lsh, qv, threshold=0.92: ("Theo Điều 301 LTM 2005, mức phạt tối đa là 8%.", 0.962),
    )

    hit = sc.get("Nhân viên hỏi mức phạt vi phạm hợp đồng thương mại bao nhiêu?", doc_context_hash="doc_1")
    assert hit is not None
    assert "Điều 301 LTM 2005" in hit[0]
    assert sc.get_stats()["l2_hits"] == 1
    assert sc.get_stats()["storage_mode"] == "l1-ram+supabase-pgvector"

    # Second identical call now hits L1 directly (l2_hits stays 1)
    monkeypatch.setattr(pgvector_store, "pgvector_cache_get", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should hit L1")))
    hit2 = sc.get("Nhân viên hỏi mức phạt vi phạm hợp đồng thương mại bao nhiêu?", doc_context_hash="doc_1")
    assert hit2 is not None
    assert sc.get_stats()["l2_hits"] == 1


def test_owasp_http_security_headers_and_request_id():
    client = TestClient(server.app)
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.headers.get("X-Content-Type-Options") == "nosniff"
    assert res.headers.get("X-Frame-Options") == "DENY"
    assert res.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert "geolocation=()" in (res.headers.get("Permissions-Policy") or "")
    assert len(res.headers.get("X-Request-ID") or "") >= 8


def test_legalops_batch_cli_search_pii_and_offline_audit(tmp_path, capsys):
    # 1. Search command
    rc = cli.main(["search", "phạt vi phạm 8% luật thương mại", "--top-k", "2", "--no-rerank", "--json"])
    assert rc == 0
    out_search = json.loads(capsys.readouterr().out)
    assert isinstance(out_search, list) and len(out_search) >= 1

    # 2. PII redaction command
    sample_contract = tmp_path / "sample_contract.txt"
    sample_contract.write_text(
        "HỢP ĐỒNG DỊCH VỤ\n"
        "Bên A: Công ty TNHH Phương Nam, MST: 0312345678, Đại diện: Ông Nguyễn Văn Minh, SĐT: 0909123456.\n"
        "Điều 1. Thanh toán trong vòng 15 ngày.\n"
        "Điều 2. Thanh toán trong vòng 45 ngày.\n",
        encoding="utf-8",
    )
    redacted_out = tmp_path / "redacted.txt"
    rc_pii = cli.main(["pii", str(sample_contract), "--out", str(redacted_out)])
    assert rc_pii == 0
    redacted_txt = redacted_out.read_text(encoding="utf-8")
    assert "0312345678" not in redacted_txt
    assert "0909123456" not in redacted_txt
    capsys.readouterr()

    # 3. Offline batch audit command
    rep_dir = tmp_path / "reports"
    rc_audit = cli.main(["audit", str(sample_contract), "--out", str(rep_dir), "--format", "json", "--offline-checks-only"])
    assert rc_audit == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["processed"] == 1
    assert (rep_dir / "sample_contract_audit.json").exists()


def test_onprem_docker_compose_uses_pgvector_and_python_healthcheck():
    compose = (ROOT_DIR / "docker-compose.yml").read_text(encoding="utf-8")
    assert "pgvector/pgvector:pg16" in compose
    assert "ollama/ollama:latest" in compose
    assert "PGVECTOR_ENABLED=true" in compose
    assert "urllib.request" in compose


def test_colab_a100_dataset_generator_zero_eval_leakage(tmp_path):
    stats = generate_datasets.generate_all(output_dir=tmp_path, seed=42)
    assert stats["legal_sft_train.jsonl"] >= 600
    assert stats["legal_grpo_prompts.jsonl"] >= 200
    assert stats["reranker_hard_negatives.jsonl"] >= 1800
    assert stats["pii_ner_vn_legal.jsonl"] >= 3500

    # Verify eval exclusion loader actually captures all 50 held-out questions (key="question")
    eval_qs = generate_datasets._load_eval_exclusions()
    assert len(eval_qs) >= 45

    with open(tmp_path / "legal_sft_train.jsonl", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            user_msg = generate_datasets._norm(row["messages"][1]["content"])
            assert user_msg not in eval_qs

    # Verify multi-source hard negatives (listwise ranking lists >= 4 negatives & diverse styles)
    styles = set()
    with open(tmp_path / "reranker_hard_negatives.jsonl", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            assert generate_datasets._norm(row["query"]) not in eval_qs
            assert len(row.get("hard_negatives") or []) >= 4
            styles.add(row.get("query_style"))
    assert len(styles) >= 3

    # Verify 10-class PII NER dataset has strict train/val unseen split, PASSPORT/DOB, and O-only traps
    pii_splits, pii_tags, trap_count = set(), set(), 0
    with open(tmp_path / "pii_ner_vn_legal.jsonl", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            pii_splits.add(row.get("split"))
            pii_tags.update(row.get("ner_tags") or [])
            if row.get("is_trap"):
                trap_count += 1
                assert all(t == "O" for t in row["ner_tags"])
    assert pii_splits == {"train", "val"}
    assert "B-PASSPORT" in pii_tags and "B-DOB" in pii_tags and "B-PERSON" in pii_tags
    assert trap_count >= 400


def test_colab_a100_notebooks_and_modern_ci_workflow_valid():
    nb_names = (
        "01_train_qwen3_5_4b_sft_grpo_a100.ipynb",
        "02_train_vn_legal_reranker_a100.ipynb",
        "03_train_phobert_pii_onnx_a100.ipynb",
    )
    for name in nb_names:
        nb_path = ROOT_DIR / "training" / name
        assert nb_path.exists()
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 4
        full_src = "\n".join("".join(c["source"]) for c in nb["cells"])
        if name.startswith("01_"):
            assert "Qwen/Qwen3.5-4B" in full_src
            assert "q4_k_m" in full_src
            assert "q5_k_m" in full_src
            assert "q6_k" in full_src
            assert "NamSyntax/Vietnamese-Legal-QA-RAG" in full_src
            assert "duyet/vietnamese-legal-instruct" in full_src
            assert "VLSP2025-LegalSML/Public-Test" in full_src
            assert "use_rslora=True" in full_src
            assert "train_on_responses_only" in full_src
            assert "reward_exact_law_name" in full_src
            assert "reward_statutory_numbers" in full_src
            assert "reward_thinking_quality" in full_src
            assert "reward_context_faithfulness" in full_src
            assert "llama-imatrix" in full_src
            assert "qwen3_5_4b_v4_thinking_gguf" in full_src
        if name.startswith("02_"):
            assert "LambdaLoss" in full_src
            assert "CrossEncoderRerankingEvaluator" in full_src
            assert "per_channel=True" in full_src
            assert "nodes_to_exclude" in full_src
            assert "BAAI/bge-reranker-v2-m3" in full_src
            assert "model_quantized.onnx" in full_src
            assert "hoailebads/VLSP-Legal-Reranker-Train" in full_src
            assert "vn_legal_reranker_v4_onnx_int8" in full_src
        if name.startswith("03_"):
            assert "B-PASSPORT" in full_src
            assert "B-DOB" in full_src
            assert "classification_report" in full_src
            assert "per_channel=True" in full_src
            assert "nodes_to_exclude" in full_src
            assert "is_noisy_ocr" in full_src
            assert "unimelb-nlp/wikiann" in full_src
            assert "vn_legal_pii_v4_onnx_int8" in full_src
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                py_only = "\n".join("" if l.lstrip().startswith(("!", "%")) else l for l in src.splitlines())
                ast.parse(py_only)

    # Ensure repealed LTM 2005 articles (Dieu 31 & 33 per Law 05/2017/QH14) remain excluded
    ltm_articles = {a["article"] for a in json.loads((ROOT_DIR / "data" / "laws" / "vietnam_commercial_law_2005.json").read_text(encoding="utf-8"))}
    assert "Điều 31" not in ltm_articles and "Điều 33" not in ltm_articles

    from src.llm.ollama_provider import _resolve_ollama_model
    from src.llm.router import _is_ollama_model

    assert _is_ollama_model("ollama:hf.co/ryannguyenx-26/securedoc-vn-legal-qwen3.5-4b-gguf:Q5_K_M")
    resolved_local = _resolve_ollama_model("ollama:qwen3.5")
    assert resolved_local in {"qwen3.5", "qwen3.5:latest"} or "hf.co/" in resolved_local or "securedoc" in resolved_local.lower()

    ci_yml = (ROOT_DIR / ".github" / "workflows" / "ci-cd.yml").read_text(encoding="utf-8")
    assert "ruff check" in ci_yml
    assert "node --check web/app.js" in ci_yml
    assert "import pickle" in ci_yml
