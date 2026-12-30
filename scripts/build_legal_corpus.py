"""
SecureDoc AI — Official Central Government Vietnamese Legal Corpus Builder
Ingests statutory articles EXCLUSIVELY from the National Database of Legal Normative Documents
(Cơ sở dữ liệu quốc gia về văn bản pháp luật Trung ương — Bộ Tư pháp: https://vbpl.vn /
https://vbpl-bientap-gateway.moj.gov.vn).

Hard Governance Gates enforced on every source document before ingestion:
  1. Central State Issuing Authority ONLY ("Quốc hội" or "Chính phủ").
  2. Official MOJ Review Gate: meta["reviewed"] MUST be True (reviewStatus in {"RV_DONE", "FPT_RV_DONE"}).
     Unreviewed drafts or in-progress records (e.g. OP_INPR / INITIAL) are strictly rejected.
  3. Legal Validity Gate: effStatus MUST NOT be "Hết hiệu lực toàn bộ" (expired documents such as
     Decree 13/2023/NĐ-CP are strictly rejected).
"""
from __future__ import annotations

import json
import re
import time
from datetime import date
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent.parent
LAWS_DIR = BASE_DIR / "data" / "laws"
MOJ_GATEWAY_DOC_URL = "https://vbpl-bientap-gateway.moj.gov.vn/api/qtdc/public/doc"
VBPL_DETAIL_URL = "https://vbpl.vn/van-ban/chi-tiet/van-ban--{vbpl_id}"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SecureDocAI-MOJ-Verifier/2.0"}
INGESTED_AT = date.today().isoformat()

ALLOWED_CENTRAL_AGENCIES = {"Quốc hội", "Chính phủ"}
ALLOWED_REVIEW_STATUSES = {"RV_DONE", "FPT_RV_DONE"}

LEGAL_TERM_CATALOG = [
    "phạt vi phạm", "8%", "bồi thường thiệt hại", "đơn phương chấm dứt", "hủy bỏ hợp đồng",
    "bất khả kháng", "đặt cọc", "bảo lãnh", "cầm cố", "thế chấp", "lãi suất", "20%",
    "chậm thanh toán", "thời hiệu khởi kiện", "hợp đồng vô hiệu", "lừa dối", "nhầm lẫn",
    "đại diện theo pháp luật", "ủy quyền", "thẩm quyền ký kết", "người có liên quan",
    "hợp đồng lao động", "thử việc", "trợ cấp thôi việc", "trợ cấp mất việc", "kỷ luật lao động",
    "bí mật kinh doanh", "bí mật công nghệ", "đào tạo nghề", "tiền lương", "làm thêm giờ",
    "dữ liệu cá nhân", "sự đồng ý", "chủ thể dữ liệu", "chuyển dữ liệu cá nhân ra nước ngoài",
    "quyền tác giả", "chương trình máy tính", "sở hữu công nghiệp", "chuyển nhượng",
    "chuyển quyền sử dụng", "sáng chế", "nhãn hiệu", "tranh chấp", "trọng tài", "tòa án",
    "hạn chế tổn thất", "miễn trách nhiệm", "bảo hành", "nghiệm thu", "giao hàng",
    "cung ứng dịch vụ", "mua bán hàng hóa", "tạm ngừng", "đình chỉ", "con dấu",
]


def _classify_penalty_scope(title: str, content: str) -> str:
    text = f"{title} {content}".lower()
    if any(k in text for k in ("phạt vi phạm", "chế tài", "kỷ luật lao động", "xử lý vi phạm")):
        return "chế tài / phạt vi phạm"
    if any(k in text for k in ("bồi thường thiệt hại", "hạn chế tổn thất", "trách nhiệm vật chất")):
        return "bồi thường thiệt hại"
    if any(k in text for k in ("vô hiệu", "hủy bỏ", "đơn phương chấm dứt", "đình chỉ")):
        return "chấm dứt / hủy bỏ / vô hiệu"
    if any(k in text for k in ("bất khả kháng", "miễn trách nhiệm")):
        return "miễn trách nhiệm / bất khả kháng"
    if any(k in text for k in ("lãi suất", "chậm thanh toán", "đặt cọc", "tiền lương", "thanh toán")):
        return "tài chính / thanh toán / bảo đảm"
    if any(k in text for k in ("dữ liệu cá nhân", "bí mật kinh doanh", "bảo mật")):
        return "bảo vệ dữ liệu / bảo mật"
    if any(k in text for k in ("đại diện", "thẩm quyền", "người có liên quan", "con dấu")):
        return "thẩm quyền ký kết / quản trị"
    if any(k in text for k in ("quyền tác giả", "chương trình máy tính", "sở hữu công nghiệp", "sáng chế")):
        return "sở hữu trí tuệ"
    return "quyền và nghĩa vụ hợp đồng"


def _extract_key_terms(title: str, content: str) -> list[str]:
    text = f"{title} {content}".lower()
    terms = [term for term in LEGAL_TERM_CATALOG if term in text]
    if not terms:
        words = [w for w in re.findall(r"[a-zà-ỹ0-9%]+", title.lower()) if len(w) > 2]
        terms = words[:5]
    return terms[:8]


def _clean_text(text: str) -> str:
    text = text.replace("\u200b", "").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines).strip()


def _verify_moj_metadata(client: httpx.Client, vbpl_id: str, expected_code: str) -> dict:
    """Verify official Ministry of Justice review status, central agency, and active legal validity."""
    resp = client.get(f"{MOJ_GATEWAY_DOC_URL}/{vbpl_id}")
    resp.raise_for_status()
    payload = resp.json()
    data = payload.get("data") or {}
    if not data:
        raise RuntimeError(f"VBPL ID {vbpl_id}: không tìm thấy dữ liệu trên cổng Bộ Tư pháp")

    doc_num = str(data.get("docNum") or "").strip()
    if doc_num.lower() != expected_code.lower():
        raise RuntimeError(f"VBPL ID {vbpl_id}: số hiệu '{doc_num}' không khớp '{expected_code}'")

    reviewed = data.get("reviewed")
    review_status = str(data.get("reviewStatus") or "")
    if reviewed is not True or review_status not in ALLOWED_REVIEW_STATUSES:
        raise RuntimeError(
            f"VBPL ID {vbpl_id} ({doc_num}): BỊ TỪ CHỐI vì chưa hoàn tất kiểm duyệt Bộ Tư pháp "
            f"(reviewed={reviewed}, reviewStatus={review_status})"
        )

    eff_name = str((data.get("effStatus") or {}).get("name") or "").strip()
    if not eff_name or "hết hiệu lực toàn bộ" in eff_name.lower() or "ngưng hiệu lực" == eff_name.lower():
        raise RuntimeError(f"VBPL ID {vbpl_id} ({doc_num}): BỊ TỪ CHỐI vì tình trạng hiệu lực='{eff_name}'")

    agency = str(data.get("agencyName") or "").strip()
    if agency and not any(ok.lower() in agency.lower() for ok in ALLOWED_CENTRAL_AGENCIES):
        raise RuntimeError(f"VBPL ID {vbpl_id} ({doc_num}): cơ quan ban hành '{agency}' không thuộc Trung ương (Quốc hội/Chính phủ)")

    return {
        "vbpl_id": str(vbpl_id),
        "doc_num": doc_num,
        "official_title": str(data.get("title") or "").strip(),
        "issuing_body": agency or "Quốc hội / Chính phủ",
        "issue_date": str(data.get("issueDate") or "")[:10],
        "effective_date": str(data.get("effFrom") or "")[:10],
        "eff_status": eff_name,
        "reviewed_by_moj": True,
        "moj_review_status": review_status,
        "source_url": VBPL_DETAIL_URL.format(vbpl_id=vbpl_id),
        "moj_api_url": f"{MOJ_GATEWAY_DOC_URL}/{vbpl_id}",
    }


_ARTICLE_HEADER_RE = re.compile(r"^Điều\s+(\d+[a-z]?)\s*[\.:\-–]?\s*(.*)$", re.I)


def _fetch_and_parse_vbpl_articles(client: httpx.Client, vbpl_id: str) -> list[dict]:
    """Fetch official SSR full-text from vbpl.vn and parse semantic prov-chapter / prov-article / prov-clause DOM."""
    resp = client.get(VBPL_DETAIL_URL.format(vbpl_id=vbpl_id))
    resp.raise_for_status()
    pushes = re.findall(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', resp.text, re.S)
    decoded = "".join(json.loads(f'"{p}"') for p in pushes)

    first_art = re.search(r"<p[^>]*prov-(?:chapter|article)[^>]*>", decoded)
    if not first_art:
        raise RuntimeError(f"VBPL ID {vbpl_id}: không tìm thấy cấu trúc điều khoản chính thức (prov-article)")

    start = max(0, first_art.start() - 1000)
    soup = BeautifulSoup(decoded[start:], "html.parser")

    articles: list[dict] = []
    current_chapter = ""
    current: dict | None = None

    for p in soup.find_all(["p", "div"]):
        classes = set(p.get("class") or [])
        if not classes.intersection({"prov-part", "prov-chapter", "prov-section", "prov-article", "prov-clause", "prov-point", "prov-content"}):
            continue

        txt = _clean_text(p.get_text(" ", strip=True))
        if not txt:
            continue

        if "prov-chapter" in classes:
            if current is not None and current["content_lines"]:
                articles.append(current)
                current = None
            if re.match(r"^Chương\b", txt, re.I) or not current_chapter:
                current_chapter = txt
            elif current_chapter and txt not in current_chapter:
                current_chapter = f"{current_chapter} — {txt}"
            continue

        if "prov-part" in classes or "prov-section" in classes:
            if current is not None and current["content_lines"]:
                articles.append(current)
                current = None
            continue

        if "prov-article" in classes:
            m = _ARTICLE_HEADER_RE.match(txt)
            if m:
                if current is not None and current["content_lines"]:
                    articles.append(current)
                art_num = m.group(1).strip()
                art_title = m.group(2).strip(" .:-–")
                current = {
                    "article_num": art_num,
                    "article": f"Điều {art_num}",
                    "title": art_title,
                    "chapter": current_chapter,
                    "content_lines": [],
                }
            elif current is not None and not current["title"] and not current["content_lines"]:
                current["title"] = txt.strip(" .:-–")
            elif current is not None:
                current["content_lines"].append(txt)
            continue

        if current is not None and classes.intersection({"prov-clause", "prov-point", "prov-content"}):
            if re.match(r"^(CHỦ TỊCH QUỐC HỘI|TM\.\s*CHÍNH PHỦ|THỦ TƯỚNG|Luật này đã được Quốc hội|Bộ luật này đã được Quốc hội)", txt, re.I):
                articles.append(current)
                current = None
                break
            current["content_lines"].append(txt)

    if current is not None and current["content_lines"]:
        articles.append(current)

    return articles


def _article_int(num_str: str) -> int:
    m = re.match(r"(\d+)", str(num_str))
    return int(m.group(1)) if m else -1


def _in_ranges(num_str: str, ranges: list[tuple[int, int]] | None) -> bool:
    if ranges is None:
        return True
    val = _article_int(num_str)
    return any(lo <= val <= hi for lo, hi in ranges)


def ingest_statute(
    client: httpx.Client,
    *,
    vbpl_id: str,
    prefix: str,
    expected_code: str,
    law_name: str,
    category: str,
    article_ranges: list[tuple[int, int]] | None,
) -> list[dict]:
    moj_meta = _verify_moj_metadata(client, vbpl_id, expected_code)
    raw_articles = _fetch_and_parse_vbpl_articles(client, vbpl_id)

    records: list[dict] = []
    seen_nums: set[str] = set()
    for art in raw_articles:
        num = art["article_num"]
        if num in seen_nums or not _in_ranges(num, article_ranges):
            continue
        content = _clean_text("\n".join(art["content_lines"]))
        if len(content) < 20:
            continue
        seen_nums.add(num)
        law_id = f"{prefix}_{num}"
        title = art["title"] or f"Quy định tại Điều {num}"
        records.append(
            {
                "id": law_id,
                "law_id": law_id,
                "vbpl_id": moj_meta["vbpl_id"],
                "code": moj_meta["doc_num"],
                "law_name": law_name,
                "issuing_body": moj_meta["issuing_body"],
                "article": art["article"],
                "title": title,
                "content": content,
                "chapter": art["chapter"],
                "penalty_scope": _classify_penalty_scope(title, content),
                "key_terms": _extract_key_terms(title, content),
                "category": category,
                "effective_date": moj_meta["effective_date"],
                "eff_status": moj_meta["eff_status"],
                "reviewed_by_moj": moj_meta["reviewed_by_moj"],
                "moj_review_status": moj_meta["moj_review_status"],
                "source_url": moj_meta["source_url"],
                "moj_api_url": moj_meta["moj_api_url"],
                "reviewed_at": INGESTED_AT,
            }
        )

    records.sort(key=lambda r: (_article_int(r["article"].replace("Điều ", "")), r["article"]))
    return records


def publish_verified_candidate_index(min_recall_at_5: float = 0.90, reuse_existing_embeddings: bool = False) -> dict:
    """Build or validate Candidate Index (.vector_cache.candidate.npz), verify MOJ provenance & Recall@5, and Atomically Swap."""
    import sys
    import numpy as np
    sys.path.insert(0, str(BASE_DIR))
    from src.legal_kb import EMBEDDING_DIM, LegalRAGEngine, _compute_laws_hash

    engine = LegalRAGEngine(laws_dir=LAWS_DIR)
    docs, files = engine._read_all_law_files()
    corpus_hash = _compute_laws_hash(files)

    if reuse_existing_embeddings and engine.embeddings is not None and len(engine.embeddings) == len(docs):
        embeddings = engine.embeddings
    elif docs:
        embeddings = engine._build_embeddings(docs)
    else:
        embeddings = np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    manifest = engine.publish_candidate_index(
        docs,
        embeddings,
        corpus_hash=corpus_hash,
        strict_moj=True,
        min_recall_at_5=min_recall_at_5,
    )
    print(
        f"[PUBLISHED INDEX] version={manifest['version']} | articles={manifest['article_count']} | "
        f"dim={manifest['embedding_dim']} | smoke_recall@5={manifest['validation']['smoke_bm25_recall_at_5']} | "
        f"sha256={manifest['sha256'][:16]}..."
    )
    return manifest


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Ingest MOJ-verified Vietnamese statutes & publish validated candidate RAG index")
    parser.add_argument("--validate-index-only", action="store_true", help="Validate existing corpus & publish index_manifest.json atomically without re-scraping vbpl.vn")
    parser.add_argument("--skip-index-build", action="store_true", help="Only download/verify MOJ JSON statutes without rebuilding embeddings")
    parser.add_argument("--min-recall5", type=float, default=0.90, help="Minimum SMOKE_SET Recall@5 gate required before atomic swap")
    args = parser.parse_args()

    LAWS_DIR.mkdir(parents=True, exist_ok=True)

    if args.validate_index_only:
        publish_verified_candidate_index(min_recall_at_5=args.min_recall5, reuse_existing_embeddings=True)
        return

    # Clear only interrupted partial embedding checkpoints; NEVER delete active .vector_cache.npz before candidate swap!
    for partial_name in (".vector_partial.npz", ".vector_partial.pkl"):
        partial_p = LAWS_DIR / partial_name
        if partial_p.exists():
            partial_p.unlink()

    # Stage new statute JSONs into .tmp files first; only replace after all MOJ gates succeed
    staged_files: list[tuple[Path, Path]] = []

    statute_groups = [
        {
            "filename": "vietnam_civil_code_2015.json",
            "sources": [
                {
                    "vbpl_id": "95942",
                    "prefix": "BLDS_2015",
                    "expected_code": "91/2015/QH13",
                    "law_name": "Bộ luật Dân sự 2015",
                    "category": "civil",
                    "article_ranges": [(116, 157), (274, 471), (513, 521), (562, 569)],
                }
            ],
        },
        {
            "filename": "vietnam_commercial_law_2005.json",
            "sources": [
                {
                    "vbpl_id": "26117",
                    "prefix": "LTM_2005",
                    "expected_code": "36/2005/QH11",
                    "law_name": "Luật Thương mại 2005",
                    "category": "commercial",
                    # Chỉ lấy các chương đang có hiệu lực (loại bỏ Điều 31 & Điều 33 đã bị bãi bỏ toàn bộ theo khoản 3 Điều 112 Luật Quản lý ngoại thương 05/2017/QH14)
                    "article_ranges": [(1, 15), (24, 30), (32, 32), (34, 62), (74, 87), (292, 319)],
                }
            ],
        },
        {
            "filename": "vietnam_labor_code_2019.json",
            "sources": [
                {
                    "vbpl_id": "139264",
                    "prefix": "BLLD_2019",
                    "expected_code": "45/2019/QH14",
                    "law_name": "Bộ luật Lao động 2019",
                    "category": "labor",
                    "article_ranges": [(13, 52), (59, 62), (90, 104), (117, 131)],
                }
            ],
        },
        {
            "filename": "vietnam_enterprise_law.json",
            "sources": [
                {
                    "vbpl_id": "142881",
                    "prefix": "LDN_2020",
                    "expected_code": "59/2020/QH14",
                    "law_name": "Luật Doanh nghiệp 2020",
                    "category": "enterprise",
                    "article_ranges": [(1, 20), (43, 45), (55, 55), (63, 63), (67, 67), (79, 79), (86, 86), (138, 138), (153, 153), (162, 162), (165, 167)],
                },
                {
                    "vbpl_id": "179095",
                    "prefix": "LDN_2025_SD",
                    "expected_code": "76/2025/QH15",
                    "law_name": "Luật sửa đổi, bổ sung một số điều của Luật Doanh nghiệp 2025",
                    "category": "enterprise",
                    "article_ranges": None,
                },
            ],
        },
        {
            "filename": "vietnam_personal_data_law.json",
            "sources": [
                {
                    "vbpl_id": "179252",
                    "prefix": "BVDLCN_2025",
                    "expected_code": "91/2025/QH15",
                    "law_name": "Luật Bảo vệ dữ liệu cá nhân 2025",
                    "category": "privacy",
                    "article_ranges": None,
                },
                {
                    "vbpl_id": "187276",
                    "prefix": "ND_356_2025",
                    "expected_code": "356/2025/NĐ-CP",
                    "law_name": "Nghị định 356/2025/NĐ-CP hướng dẫn Luật Bảo vệ dữ liệu cá nhân",
                    "category": "privacy",
                    "article_ranges": [(1, 30)],
                },
            ],
        },
        {
            "filename": "vietnam_ip_law.json",
            "sources": [
                {
                    "vbpl_id": "16748",
                    "prefix": "LSHTT_2005",
                    "expected_code": "50/2005/QH11",
                    "law_name": "Luật Sở hữu trí tuệ 2005",
                    "category": "intellectual_property",
                    "article_ranges": [(13, 55), (138, 150)],
                },
                {
                    "vbpl_id": "187492",
                    "prefix": "LSHTT_2025_SD",
                    "expected_code": "131/2025/QH15",
                    "law_name": "Luật sửa đổi, bổ sung một số điều của Luật Sở hữu trí tuệ 2025",
                    "category": "intellectual_property",
                    "article_ranges": None,
                },
            ],
        },
    ]

    grand_total = 0
    with httpx.Client(timeout=40.0, follow_redirects=True, verify=False, headers=HEADERS) as client:
        for group in statute_groups:
            combined: list[dict] = []
            for src in group["sources"]:
                recs = ingest_statute(client, **src)
                combined.extend(recs)
                print(
                    f"  [VERIFIED MOJ] ID={src['vbpl_id']:6s} | {src['expected_code']:15s} | "
                    f"{recs[0]['moj_review_status'] if recs else 'N/A':11s} | "
                    f"{recs[0]['eff_status'] if recs else 'N/A':22s} -> {len(recs):3d} điều"
                )
                time.sleep(0.2)
            out_path = LAWS_DIR / group["filename"]
            tmp_out = out_path.with_suffix(".json.tmp")
            tmp_out.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
            staged_files.append((tmp_out, out_path))
            print(f"[STAGED] {group['filename']:34s} : {len(combined):3d} điều\n")
            grand_total += len(combined)

    # Atomically promote all verified statute JSON files
    expected_names = {dst.name for _, dst in staged_files} | {"index_manifest.json"}
    for tmp_out, out_path in staged_files:
        tmp_out.replace(out_path)
    for extra_json in LAWS_DIR.glob("*.json"):
        if extra_json.name not in expected_names:
            extra_json.unlink()

    print(f"=== TỔNG CỘNG ĐIỀU LUẬT CHÍNH THỐNG TRUNG ƯƠNG ĐÃ KIỂM DUYỆT (MOJ VBPL): {grand_total} ===")
    if not args.skip_index_build:
        publish_verified_candidate_index(min_recall_at_5=args.min_recall5, reuse_existing_embeddings=False)


if __name__ == "__main__":
    main()
