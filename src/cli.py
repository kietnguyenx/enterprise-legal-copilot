"""
SecureDoc AI — Enterprise LegalOps Batch CLI
Companion terminal tool for batch contract auditing, offline PII redaction, and MOJ Legal RAG lookup.

Examples:
  python -m src.cli search "mức phạt vi phạm hợp đồng thương mại tối đa" --top-k 5
  python -m src.cli pii contract.docx --out redacted.txt
  python -m src.cli audit ./contracts/ --out ./reports/ --format md --role party_b
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

from src.analyzer import audit_document
from src.contradictions import detect_internal_contradictions
from src.exporter import generate_audit_markdown, generate_audit_docx
from src.ingestion import extract_text
from src.legal_kb import get_rag_engine
from src.privacy import redact_pii_vault, restore_pii

_SUPPORTED_EXTS = {".pdf", ".docx", ".txt", ".md", ".csv", ".png", ".jpg", ".jpeg", ".webp"}


def _read_path_text(file_path: Path) -> str:
    raw_bytes = file_path.read_bytes()
    buf = io.BytesIO(raw_bytes)
    buf.name = file_path.name
    return extract_text(buf)


def cmd_search(args: argparse.Namespace) -> int:
    rag = get_rag_engine()
    hits = rag.retrieve_relevant_laws(args.query, top_k=args.top_k, apply_reranker=not args.no_rerank)
    if args.json:
        print(json.dumps(hits, ensure_ascii=False, indent=2))
        return 0
    for idx, h in enumerate(hits, 1):
        print(f"[{idx}] {h.get('law_name')} — {h.get('article')}: {h.get('title')}")
        print(f"    Score: {h.get('relevance_score')} | {str(h.get('content') or '')[:220]}...\n")
    return 0


def cmd_pii(args: argparse.Namespace) -> int:
    target = Path(args.input)
    if not target.is_file():
        print(f"❌ Không tìm thấy tệp: {target}", file=sys.stderr)
        return 1
    raw_text = _read_path_text(target)
    cleaned, counts, vault = redact_pii_vault(raw_text)
    if args.out:
        Path(args.out).write_text(cleaned, encoding="utf-8")
    else:
        print(cleaned)
    print(f"🛡️ PII Vault v2 summary: {json.dumps(counts, ensure_ascii=False)} (vault keys={len(vault)})", file=sys.stderr)
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    target = Path(args.input)
    if target.is_file():
        files = [target]
    elif target.is_dir():
        files = sorted(p for p in target.iterdir() if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTS)
    else:
        print(f"❌ Không tìm thấy tệp/thư mục: {target}", file=sys.stderr)
        return 1

    if not files:
        print("⚠️ Không có tệp hợp đồng hợp lệ trong thư mục.", file=sys.stderr)
        return 1

    out_dir = Path(args.out) if args.out else Path("audit_reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []
    for fpath in files:
        print(f"⏳ Đang thẩm định: {fpath.name} ...", file=sys.stderr)
        raw_text = _read_path_text(fpath)
        if args.no_pii:
            cleaned, vault = raw_text, {}
        else:
            cleaned, _, vault = redact_pii_vault(raw_text)

        if args.offline_checks_only:
            contras = detect_internal_contradictions(cleaned)
            result = {
                "file_name": fpath.name,
                "risk_score": min(100, 20 + len(contras) * 20),
                "risk_level": "HIGH RISK" if len(contras) >= 3 else ("MEDIUM RISK" if contras else "LOW RISK"),
                "internal_contradictions": contras,
            }
        else:
            result = audit_document(cleaned, model_name=args.model, party_role=args.role)

        stem = fpath.stem
        if args.format == "json":
            out_file = out_dir / f"{stem}_audit.json"
            out_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        elif args.format == "docx" and not args.offline_checks_only:
            out_file = out_dir / f"{stem}_audit.docx"
            out_file.write_bytes(generate_audit_docx(fpath.name, result))
        else:
            out_file = out_dir / f"{stem}_audit.md"
            if args.offline_checks_only:
                lines = [f"# Kiểm tra nhanh {fpath.name}", f"- Mâu thuẫn nội bộ: {len(result['internal_contradictions'])}"]
                for c in result["internal_contradictions"]:
                    lines.append(f"  - **{c.get('type')}**: {c.get('message')}")
                md_text = "\n".join(lines)
            else:
                md_text = generate_audit_markdown(fpath.name, result).decode("utf-8", errors="ignore")
                if args.restore_pii and vault:
                    md_text = restore_pii(md_text, vault)
            out_file.write_text(md_text, encoding="utf-8")

        summary_rows.append(
            {
                "file": fpath.name,
                "risk_score": result.get("risk_score"),
                "risk_level": result.get("risk_level"),
                "output": str(out_file),
            }
        )

    print(json.dumps({"processed": len(summary_rows), "results": summary_rows}, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="securedoc", description="SecureDoc AI — LegalOps Batch CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_search = sub.add_parser("search", help="Tra cứu Hybrid RAG kho 591 điều luật Bộ Tư pháp")
    p_search.add_argument("query", help="Câu hỏi hoặc từ khóa pháp lý")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--no-rerank", action="store_true")
    p_search.add_argument("--json", action="store_true")
    p_search.set_defaults(func=cmd_search)

    p_pii = sub.add_parser("pii", help="Che ẩn PII tiếng Việt cục bộ 100% (Smart PII Token Vault v2)")
    p_pii.add_argument("input", help="Đường dẫn tệp hợp đồng (.pdf/.docx/.txt)")
    p_pii.add_argument("--out", help="Đường dẫn tệp văn bản đầu ra sau khi che PII")
    p_pii.set_defaults(func=cmd_pii)

    p_audit = sub.add_parser("audit", help="Thẩm định hàng loạt 1 tệp hoặc cả thư mục hợp đồng")
    p_audit.add_argument("input", help="Tệp hoặc thư mục chứa hợp đồng")
    p_audit.add_argument("--out", default="audit_reports", help="Thư mục lưu báo cáo")
    p_audit.add_argument("--format", choices=["md", "json", "docx"], default="md")
    p_audit.add_argument("--model", default="gemini-3.5-flash-lite")
    p_audit.add_argument("--role", choices=["neutral", "party_a", "party_b", "employee"], default="neutral")
    p_audit.add_argument("--no-pii", action="store_true")
    p_audit.add_argument("--restore-pii", action="store_true")
    p_audit.add_argument("--offline-checks-only", action="store_true", help="Chạy kiểm tra mâu thuẫn nội bộ 0-token không gọi LLM")
    p_audit.set_defaults(func=cmd_audit)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
