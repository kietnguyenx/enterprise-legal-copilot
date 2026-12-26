"""Measure Citation Hallucination Reduction & Verified Clause Recall (Baseline Raw LLM vs Full Pipeline).

Runs every contract in `data/eval/legal_qa_eval_v1.json` through:
  1. Baseline (`no_verifier_result`): Raw LLM contract audit WITHOUT MOJ RAG Grounding,
     WITHOUT Clause Checklist, and WITHOUT `legal_verifier.py` / Self-Healing.
     Its raw output is then scored read-only against the exact extracted clauses and
     MOJ Ground-Truth RAG laws for that contract to measure real ungrounded/expired citations
     and missed clauses.
  2. Full Pipeline (`verified_result`): Full `audit_document()` pipeline with Clause Extractor,
     Weighted-RRF Multi-Query MOJ RAG, `verify_and_reconcile_audit()`, and Conditional Self-Healing.

Saves measured results directly into the dataset JSON (and an optional summary report) so
`scripts/eval_rag.py --dataset ...` computes real Verified Clause Recall & Citation Hallucination Rate.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analyzer import _safe_parse_audit_json, audit_document
from src.legal_kb import get_rag_engine
from src.legal_verifier import (
    extract_document_clauses,
    retrieve_laws_multi_query,
    verify_and_reconcile_audit,
)
from src.llm import call_with_fallback
from src.prompts import PROMPT_VERSION


def _build_raw_baseline_prompt(contract_text: str) -> str:
    """Realistic Raw-LLM audit prompt WITHOUT RAG Ground-Truth, WITHOUT Clause Checklist, WITHOUT Verifier."""
    return f"""Bạn là chuyên gia pháp lý Việt Nam. Hãy rà soát hợp đồng sau, chỉ ra các điều khoản rủi ro và trích dẫn cụ thể các Điều luật và văn bản pháp luật Việt Nam liên quan (Bộ luật Dân sự, Luật Thương mại, Bộ luật Lao động, Nghị định/Luật bảo vệ dữ liệu cá nhân, Luật SHTT, Luật Doanh nghiệp).

HỢP ĐỒNG:
{contract_text}

Trả về duy nhất 1 đối tượng JSON hợp lệ:
{{
  "risk_score": <0-100>,
  "executive_summary": "<Tóm tắt 2-3 câu rủi ro chính kèm Điều luật và tên văn bản pháp luật liên quan>",
  "recommendation": "<Khuyến nghị hành động kèm căn cứ pháp lý cụ thể>",
  "clauses": [
    {{
      "ref": "<Tên điều khoản>",
      "topic": "<Chủ đề>",
      "status": "<Cao / Trung bình / Thấp>",
      "action": "<Đề xuất sửa / Cần xem xét / Chấp nhận>",
      "note": "<Giải thích rủi ro và viện dẫn cụ thể Điều X của văn bản luật tương ứng>"
    }}
  ],
  "source_quote": "<Trích 1 câu rủi ro nổi bật nhất trong hợp đồng>"
}}
"""


def run_hallucination_benchmark(
    dataset_path: str = "data/eval/legal_qa_eval_v1.json",
    model_name: str = "gemini-3.5-flash-lite",
    output_report: str | None = "data/eval/hallucination_benchmark_report.json",
) -> dict:
    ds_path = Path(dataset_path)
    dataset = json.loads(ds_path.read_text(encoding="utf-8"))
    contracts = dataset.get("contracts") or []
    if not contracts:
        raise ValueError(f"Không có hợp đồng mẫu nào trong {dataset_path}")

    engine = get_rag_engine()
    per_contract: list[dict] = []

    print(f"=== SecureDoc AI — Citation Hallucination Benchmark ({len(contracts)} contracts, model={model_name}, Prompt {PROMPT_VERSION}) ===")

    for idx, case in enumerate(contracts, 1):
        cid = case.get("id", f"c{idx:02d}")
        text = str(case["text"])
        extracted = extract_document_clauses(text)
        # Retrieve MOJ ground-truth laws once as the shared grading rubric for this contract
        ground_truth_laws = retrieve_laws_multi_query(engine, text, extracted, max_laws=6)

        # 1. Baseline: Raw LLM (no RAG grounding, no clause checklist, no verifier / self-healing)
        t0 = time.perf_counter()
        raw_prompt = _build_raw_baseline_prompt(text)
        raw_text = call_with_fallback(raw_prompt, primary_model=model_name, json_mode=True)
        base_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        base_parsed = _safe_parse_audit_json(raw_text)
        # Score read-only using the exact same verifier rubric WITHOUT altering baseline's clauses/quotes
        base_scored = verify_and_reconcile_audit(copy.deepcopy(base_parsed), text, extracted, ground_truth_laws)
        base_ver = base_scored.get("verification") or {}
        # Preserve raw baseline clauses + attach read-only verification scores for eval_rag.py
        case["no_verifier_result"] = {
            "model": model_name,
            "latency_ms": base_ms,
            "risk_score": base_parsed.get("risk_score"),
            "clauses": base_parsed.get("clauses") or [],
            "verification": {
                "coverage_pct": base_ver.get("coverage_pct"),
                "missed_clauses": base_ver.get("missed_clauses"),
                "quote_verified": base_ver.get("quote_verified"),
                "quote_auto_corrected": base_ver.get("quote_auto_corrected"),
                "verified_law_articles": base_ver.get("verified_law_articles") or [],
                "ungrounded_law_articles": base_ver.get("ungrounded_law_articles") or [],
            },
        }

        # 2. Full Pipeline: Clause Extractor + Multi-Query MOJ RAG + Verifier + Conditional Self-Healing
        t1 = time.perf_counter()
        full_out = audit_document(text, model_name=model_name, party_role="neutral")
        full_ms = round((time.perf_counter() - t1) * 1000.0, 1)
        full_ver = full_out.get("verification") or {}
        case["verified_result"] = {
            "model": model_name,
            "latency_ms": full_ms,
            "risk_score": full_out.get("risk_score"),
            "clauses": full_out.get("clauses") or [],
            "verification": {
                "coverage_pct": full_ver.get("coverage_pct"),
                "missed_clauses": full_ver.get("missed_clauses"),
                "quote_verified": full_ver.get("quote_verified"),
                "quote_auto_corrected": full_ver.get("quote_auto_corrected"),
                "self_healed_clauses": full_ver.get("self_healed_clauses", 0),
                "self_healed_citations": full_ver.get("self_healed_citations", 0),
                "verified_law_articles": full_ver.get("verified_law_articles") or [],
                "ungrounded_law_articles": full_ver.get("ungrounded_law_articles") or [],
            },
        }

        b_v = len(base_ver.get("verified_law_articles") or [])
        b_u = len(base_ver.get("ungrounded_law_articles") or [])
        f_v = len(full_ver.get("verified_law_articles") or [])
        f_u = len(full_ver.get("ungrounded_law_articles") or [])

        row = {
            "id": cid,
            "title": case.get("title", ""),
            "baseline_coverage_pct": base_ver.get("coverage_pct"),
            "verified_coverage_pct": full_ver.get("coverage_pct"),
            "baseline_verified_laws": b_v,
            "baseline_ungrounded_laws": b_u,
            "baseline_ungrounded_list": base_ver.get("ungrounded_law_articles") or [],
            "full_verified_laws": f_v,
            "full_ungrounded_laws": f_u,
            "full_ungrounded_list": full_ver.get("ungrounded_law_articles") or [],
            "self_healed_citations": full_ver.get("self_healed_citations", 0),
            "baseline_latency_ms": base_ms,
            "full_latency_ms": full_ms,
        }
        per_contract.append(row)
        print(
            f"  [{idx:02d}/{len(contracts):02d}] {cid:<28} | "
            f"Cov: {base_ver.get('coverage_pct', 0):5.1f}% -> {full_ver.get('coverage_pct', 0):5.1f}% | "
            f"Ungrounded: {b_u}/{b_v+b_u} -> {f_u}/{f_v+f_u} "
            f"(healed={full_ver.get('self_healed_citations', 0)})",
            flush=True,
        )
        # Incremental checkpoint after each contract
        ds_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save measured results back into dataset JSON
    ds_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compute aggregate summary using eval_rag._contract_metrics
    from scripts.eval_rag import _contract_metrics
    agg = _contract_metrics(contracts)

    summary = {
        "prompt_version": PROMPT_VERSION,
        "model": model_name,
        "dataset": str(dataset_path),
        "contracts_evaluated": len(contracts),
        "aggregate": agg,
        "per_contract": per_contract,
    }
    print("\n=== Summary ===")
    print(f"  Clause Detection Recall    : {(agg['clause_detection_recall'] or 0)*100:.1f}%")
    print(f"  Baseline Clause Recall     : {(agg['no_verifier_clause_recall'] or 0)*100:.1f}%")
    print(f"  Verified Clause Recall     : {(agg['verified_clause_recall'] or 0)*100:.1f}%")
    print(f"  Baseline Risk Recall       : {(agg['no_verifier_risk_clause_recall'] or 0)*100:.1f}%")
    print(f"  Verified Risk Recall       : {(agg['verified_risk_clause_recall'] or 0)*100:.1f}%")
    print(
        f"  Citation Hallucination Rate: "
        f"{agg['citation_hallucination_no_verifier_pct']:.1f}% (Raw LLM) -> "
        f"{agg['citation_hallucination_verified_pct']:.1f}% (With Verifier)"
    )

    if output_report:
        out = Path(output_report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Citation Hallucination Reduction (Raw LLM vs Full Verifier Pipeline)")
    parser.add_argument("--dataset", default="data/eval/legal_qa_eval_v1.json")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--output", default="data/eval/hallucination_benchmark_report.json")
    args = parser.parse_args()
    run_hallucination_benchmark(dataset_path=args.dataset, model_name=args.model, output_report=args.output)
