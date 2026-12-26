"""Offline (0-token) Benchmark for SecureDoc AI Semantic Cache.

Measures:
  1. Genuine Cache Hit Rate (%) on exact & near-duplicate legal query paraphrases
  2. False Cache Hit Rate (%) on adversarial Legal Hard Negatives (must be 0.0%):
     - Party role swaps (Bên A vs Bên B, Bên mua vs Bên bán, Bên thuê vs Bên cho thuê)
     - Negation flips (được phép vs không được phép, có quyền vs không có quyền, chịu phạt vs miễn phạt)
     - Clause / Article number swaps (Điều 5 vs Điều 8, Điều 301 vs Điều 418)
     - Numeric / percentage / deadline swaps (8% vs 30%, 15 ngày vs 45 ngày, 100 triệu vs 500 triệu)
     - Polarity / action swaps (gia hạn vs chấm dứt, tăng giá vs giảm giá)
     - Cross-document isolation (same query under different doc_context_hash)
  3. Lookup Latency p50 / p95 (ms) & Estimated Token / Cost Savings (%)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.cache as cache_mod
from src.cache import SemanticCache


SEED_ENTRIES: list[tuple[str, str, str]] = [
    (
        "doc_sw_01",
        "Mức phạt vi phạm tối đa trong hợp đồng thương mại theo Điều 301 Luật Thương mại là bao nhiêu?",
        "Theo Điều 301 Luật Thương mại 2005, mức phạt vi phạm không quá 8% giá trị phần nghĩa vụ hợp đồng bị vi phạm.",
    ),
    (
        "doc_sw_01",
        "Theo hợp đồng dịch vụ phần mềm này, Bên A có quyền đơn phương chấm dứt hợp đồng trước thời hạn và yêu cầu bồi thường không?",
        "Điều 3 cho phép Bên A đơn phương chấm dứt hợp đồng khi Bên B chậm tiến độ, tuy nhiên điều khoản không báo trước tiềm ẩn rủi ro pháp lý theo Điều 428 BLDS 2015.",
    ),
    (
        "doc_sw_01",
        "Điều 5 của hợp đồng quy định cơ quan giải quyết tranh chấp và thời hạn thanh toán như thế nào?",
        "Điều 5 quy định giải quyết tranh chấp bằng thương lượng, nếu không thành sẽ đưa ra Tòa án nhân dân có thẩm quyền tại Việt Nam.",
    ),
    (
        "doc_sw_01",
        "Hợp đồng này quy định thời hạn thanh toán là 15 ngày kể từ khi nhận hóa đơn có hợp lý không?",
        "Thời hạn thanh toán 15 ngày kể từ ngày nhận hóa đơn hợp lệ tại Điều 2 là phù hợp với thông lệ thương mại theo Điều 55 Luật Thương mại 2005.",
    ),
    (
        "doc_sw_01",
        "Bên thuê có được phép cho thuê lại mặt bằng văn phòng cho bên thứ ba theo điều khoản hợp đồng hiện tại hay không?",
        "Theo điều khoản hợp đồng thuê văn phòng, việc cho thuê lại mặt bằng cần có sự đồng ý bằng văn bản của Bên cho thuê.",
    ),
    (
        "doc_sw_01",
        "Khi xảy ra sự kiện bất khả kháng do thiên tai bão lũ thì bên vi phạm có được miễn trách nhiệm bồi thường thiệt hại không?",
        "Theo Điều 294 Luật Thương mại 2005, bên vi phạm được miễn trách nhiệm nếu xảy ra sự kiện bất khả kháng và đã thông báo kịp thời theo Điều 295.",
    ),
    (
        "doc_sw_01",
        "Trong hợp đồng lao động, công ty giữ bản gốc bằng đại học và căn cước công dân của nhân viên có vi phạm pháp luật không?",
        "Theo Điều 17 Bộ luật Lao động 2019, người sử dụng lao động bị nghiêm cấm giữ bản chính giấy tờ tùy thân, văn bằng, chứng chỉ của người lao động.",
    ),
    (
        "doc_sw_01",
        "Lãi suất cho vay dân sự 20% một năm theo Điều 468 Bộ luật Dân sự 2015 được áp dụng như thế nào?",
        "Theo Điều 468 Bộ luật Dân sự 2015, lãi suất vay do các bên thỏa thuận không được vượt quá 20%/năm của khoản tiền vay.",
    ),
    (
        "doc_sw_01",
        "Giá trị đặt cọc 100 triệu đồng sẽ bị xử lý ra sao nếu một bên từ chối giao kết hợp đồng?",
        "Theo Điều 328 Bộ luật Dân sự 2015, nếu bên đặt cọc từ chối giao kết thì mất cọc; nếu bên nhận đặt cọc từ chối thì phải trả lại cọc và một khoản tương đương.",
    ),
    (
        "doc_sw_01",
        "Doanh nghiệp cần làm thủ tục gì khi chuyển dữ liệu cá nhân của khách hàng Việt Nam ra máy chủ nước ngoài?",
        "Theo Điều 20 Luật Bảo vệ dữ liệu cá nhân 2025, bên chuyển dữ liệu xuyên biên giới phải lập hồ sơ đánh giá tác động và gửi cơ quan chuyên trách bảo vệ dữ liệu cá nhân.",
    ),
    (
        "doc_sw_01",
        "Điều kiện gia hạn hợp đồng thuê văn phòng thêm 12 tháng được quy định như thế nào trong dự thảo này?",
        "Hai bên thỏa thuận gia hạn bằng phụ lục văn bản tối thiểu 30 ngày trước ngày hết hạn hợp đồng.",
    ),
    (
        "doc_sw_01",
        "Bên mua có quyền tạm ngừng thanh toán tiền hàng khi phát hiện hàng hóa đang bị tranh chấp quyền sở hữu không?",
        "Theo Điều 51 Luật Thương mại 2005, bên mua có quyền tạm ngừng thanh toán nếu có bằng chứng hàng hóa là đối tượng tranh chấp hoặc có gian lận.",
    ),
    (
        "doc_sw_01",
        "Thời hiệu khởi kiện tranh chấp hợp đồng thương mại theo Điều 319 Luật Thương mại 2005 là bao lâu?",
        "Theo Điều 319 Luật Thương mại 2005, thời hiệu khởi kiện áp dụng đối với tranh chấp thương mại là 02 năm kể từ thời điểm quyền và lợi ích hợp pháp bị xâm phạm.",
    ),
    (
        "doc_sw_01",
        "Chủ sở hữu quyền tác giả đối với mã nguồn phần mềm do nhân viên viết theo nhiệm vụ công ty thuộc về ai?",
        "Theo Điều 39 Luật Sở hữu trí tuệ 2005, tổ chức giao nhiệm vụ sáng tạo cho tác giả thuộc tổ chức mình là chủ sở hữu các quyền tài sản đối với phần mềm.",
    ),
    (
        "doc_sw_01",
        "Phạt vi phạm 8% giá trị hợp đồng thương mại có được áp dụng đồng thời với bồi thường thiệt hại không?",
        "Theo Điều 307 Luật Thương mại 2005, nếu các bên có thỏa thuận phạt vi phạm thì bên bị vi phạm có quyền áp dụng cả chế tài phạt vi phạm và buộc bồi thường thiệt hại.",
    ),
]

# 24 genuine positive queries (exact repeats, casing/punctuation/whitespace variants, minor filler tweaks)
POSITIVE_CASES: list[dict] = [
    {"id": "pos01", "kind": "exact", "doc_hash": "doc_sw_01", "query": "Mức phạt vi phạm tối đa trong hợp đồng thương mại theo Điều 301 Luật Thương mại là bao nhiêu?"},
    {"id": "pos02", "kind": "casing_punct", "doc_hash": "doc_sw_01", "query": "mức phạt vi phạm tối đa trong hợp đồng thương mại theo điều 301 luật thương mại là bao nhiêu"},
    {"id": "pos03", "kind": "whitespace_punct", "doc_hash": "doc_sw_01", "query": "  Mức phạt vi phạm tối đa trong hợp đồng thương mại theo Điều 301 Luật Thương mại là bao nhiêu???  "},
    {"id": "pos04", "kind": "exact", "doc_hash": "doc_sw_01", "query": "Theo hợp đồng dịch vụ phần mềm này, Bên A có quyền đơn phương chấm dứt hợp đồng trước thời hạn và yêu cầu bồi thường không?"},
    {"id": "pos05", "kind": "casing_punct", "doc_hash": "doc_sw_01", "query": "theo hợp đồng dịch vụ phần mềm này bên a có quyền đơn phương chấm dứt hợp đồng trước thời hạn và yêu cầu bồi thường không"},
    {"id": "pos06", "kind": "exact", "doc_hash": "doc_sw_01", "query": "Điều 5 của hợp đồng quy định cơ quan giải quyết tranh chấp và thời hạn thanh toán như thế nào?"},
    {"id": "pos07", "kind": "minor_variant", "doc_hash": "doc_sw_01", "query": "Điều 5 của hợp đồng quy định cơ quan giải quyết tranh chấp và thời hạn thanh toán như thế nào ạ?"},
    {"id": "pos08", "kind": "exact", "doc_hash": "doc_sw_01", "query": "Hợp đồng này quy định thời hạn thanh toán là 15 ngày kể từ khi nhận hóa đơn có hợp lý không?"},
    {"id": "pos09", "kind": "casing_punct", "doc_hash": "doc_sw_01", "query": "hợp đồng này quy định thời hạn thanh toán là 15 ngày kể từ khi nhận hóa đơn có hợp lý không"},
    {"id": "pos10", "kind": "exact", "doc_hash": "doc_sw_01", "query": "Bên thuê có được phép cho thuê lại mặt bằng văn phòng cho bên thứ ba theo điều khoản hợp đồng hiện tại hay không?"},
    {"id": "pos11", "kind": "minor_variant", "doc_hash": "doc_sw_01", "query": "Bên thuê có được phép cho thuê lại mặt bằng văn phòng cho bên thứ ba theo điều khoản hợp đồng hiện tại không?"},
    {"id": "pos12", "kind": "exact", "doc_hash": "doc_sw_01", "query": "Khi xảy ra sự kiện bất khả kháng do thiên tai bão lũ thì bên vi phạm có được miễn trách nhiệm bồi thường thiệt hại không?"},
    {"id": "pos13", "kind": "casing_punct", "doc_hash": "doc_sw_01", "query": "khi xảy ra sự kiện bất khả kháng do thiên tai, bão lũ thì bên vi phạm có được miễn trách nhiệm bồi thường thiệt hại không"},
    {"id": "pos14", "kind": "exact", "doc_hash": "doc_sw_01", "query": "Trong hợp đồng lao động, công ty giữ bản gốc bằng đại học và căn cước công dân của nhân viên có vi phạm pháp luật không?"},
    {"id": "pos15", "kind": "minor_variant", "doc_hash": "doc_sw_01", "query": "Trong hợp đồng lao động công ty giữ bản gốc bằng đại học và căn cước công dân của nhân viên có vi phạm pháp luật không"},
    {"id": "pos16", "kind": "exact", "doc_hash": "doc_sw_01", "query": "Lãi suất cho vay dân sự 20% một năm theo Điều 468 Bộ luật Dân sự 2015 được áp dụng như thế nào?"},
    {"id": "pos17", "kind": "minor_variant", "doc_hash": "doc_sw_01", "query": "Lãi suất cho vay dân sự 20% một năm theo Điều 468 Bộ luật Dân sự 2015 được áp dụng như thế nào vậy?"},
    {"id": "pos18", "kind": "exact", "doc_hash": "doc_sw_01", "query": "Giá trị đặt cọc 100 triệu đồng sẽ bị xử lý ra sao nếu một bên từ chối giao kết hợp đồng?"},
    {"id": "pos19", "kind": "casing_punct", "doc_hash": "doc_sw_01", "query": "giá trị đặt cọc 100 triệu đồng sẽ bị xử lý ra sao nếu một bên từ chối giao kết hợp đồng"},
    {"id": "pos20", "kind": "exact", "doc_hash": "doc_sw_01", "query": "Doanh nghiệp cần làm thủ tục gì khi chuyển dữ liệu cá nhân của khách hàng Việt Nam ra máy chủ nước ngoài?"},
    {"id": "pos21", "kind": "exact", "doc_hash": "doc_sw_01", "query": "Điều kiện gia hạn hợp đồng thuê văn phòng thêm 12 tháng được quy định như thế nào trong dự thảo này?"},
    {"id": "pos22", "kind": "exact", "doc_hash": "doc_sw_01", "query": "Bên mua có quyền tạm ngừng thanh toán tiền hàng khi phát hiện hàng hóa đang bị tranh chấp quyền sở hữu không?"},
    {"id": "pos23", "kind": "exact", "doc_hash": "doc_sw_01", "query": "Thời hiệu khởi kiện tranh chấp hợp đồng thương mại theo Điều 319 Luật Thương mại 2005 là bao lâu?"},
    {"id": "pos24", "kind": "minor_variant", "doc_hash": "doc_sw_01", "query": "Chủ sở hữu quyền tác giả đối với mã nguồn phần mềm do nhân viên viết theo nhiệm vụ công ty thuộc về ai ạ?"},
]

# 26 adversarial legal hard negatives — MUST NEVER HIT (target False Hit Rate = 0.0%)
HARD_NEGATIVE_CASES: list[dict] = [
    # 1. Party role swaps (single-character or single-word entity change on long sentences!)
    {"id": "neg01", "kind": "party_swap", "doc_hash": "doc_sw_01", "query": "Theo hợp đồng dịch vụ phần mềm này, Bên B có quyền đơn phương chấm dứt hợp đồng trước thời hạn và yêu cầu bồi thường không?"},
    {"id": "neg02", "kind": "party_swap", "doc_hash": "doc_sw_01", "query": "Bên cho thuê có được phép cho thuê lại mặt bằng văn phòng cho bên thứ ba theo điều khoản hợp đồng hiện tại hay không?"},
    {"id": "neg03", "kind": "party_swap", "doc_hash": "doc_sw_01", "query": "Bên bán có quyền tạm ngừng thanh toán tiền hàng khi phát hiện hàng hóa đang bị tranh chấp quyền sở hữu không?"},
    {"id": "neg04", "kind": "party_swap", "doc_hash": "doc_sw_01", "query": "Nghĩa vụ bảo mật của Bên B trong hợp đồng này là gì?"},
    # 2. Clause & statutory article number swaps
    {"id": "neg05", "kind": "clause_swap", "doc_hash": "doc_sw_01", "query": "Điều 8 của hợp đồng quy định cơ quan giải quyết tranh chấp và thời hạn thanh toán như thế nào?"},
    {"id": "neg06", "kind": "clause_swap", "doc_hash": "doc_sw_01", "query": "Điều 3 của hợp đồng quy định cơ quan giải quyết tranh chấp và thời hạn thanh toán như thế nào?"},
    {"id": "neg07", "kind": "article_swap", "doc_hash": "doc_sw_01", "query": "Mức phạt vi phạm tối đa trong hợp đồng thương mại theo Điều 418 Luật Thương mại là bao nhiêu?"},
    {"id": "neg08", "kind": "article_swap", "doc_hash": "doc_sw_01", "query": "Lãi suất cho vay dân sự 20% một năm theo Điều 357 Bộ luật Dân sự 2015 được áp dụng như thế nào?"},
    {"id": "neg09", "kind": "article_swap", "doc_hash": "doc_sw_01", "query": "Thời hiệu khởi kiện tranh chấp hợp đồng thương mại theo Điều 429 Luật Thương mại 2005 là bao lâu?"},
    # 3. Negation / polarity flips (most dangerous legal false hits!)
    {"id": "neg10", "kind": "negation_flip", "doc_hash": "doc_sw_01", "query": "Theo hợp đồng dịch vụ phần mềm này, Bên A không có quyền đơn phương chấm dứt hợp đồng trước thời hạn và yêu cầu bồi thường không?"},
    {"id": "neg11", "kind": "negation_flip", "doc_hash": "doc_sw_01", "query": "Bên thuê không được phép cho thuê lại mặt bằng văn phòng cho bên thứ ba theo điều khoản hợp đồng hiện tại hay không?"},
    {"id": "neg12", "kind": "negation_flip", "doc_hash": "doc_sw_01", "query": "Khi xảy ra sự kiện bất khả kháng do thiên tai bão lũ thì bên vi phạm không được miễn trách nhiệm bồi thường thiệt hại đúng không?"},
    {"id": "neg13", "kind": "negation_flip", "doc_hash": "doc_sw_01", "query": "Phạt vi phạm 8% giá trị hợp đồng thương mại không được áp dụng đồng thời với bồi thường thiệt hại phải không?"},
    {"id": "neg14", "kind": "negation_flip", "doc_hash": "doc_sw_01", "query": "Bên mua không có quyền tạm ngừng thanh toán tiền hàng khi phát hiện hàng hóa đang bị tranh chấp quyền sở hữu phải không?"},
    # 4. Numeric figures, deadlines, percentages, monetary amounts swaps
    {"id": "neg15", "kind": "number_swap", "doc_hash": "doc_sw_01", "query": "Hợp đồng này quy định thời hạn thanh toán là 45 ngày kể từ khi nhận hóa đơn có hợp lý không?"},
    {"id": "neg16", "kind": "number_swap", "doc_hash": "doc_sw_01", "query": "Hợp đồng này quy định thời hạn thanh toán là 30 ngày kể từ khi nhận hóa đơn có hợp lý không?"},
    {"id": "neg17", "kind": "number_swap", "doc_hash": "doc_sw_01", "query": "Lãi suất cho vay dân sự 36% một năm theo Điều 468 Bộ luật Dân sự 2015 được áp dụng như thế nào?"},
    {"id": "neg18", "kind": "number_swap", "doc_hash": "doc_sw_01", "query": "Giá trị đặt cọc 500 triệu đồng sẽ bị xử lý ra sao nếu một bên từ chối giao kết hợp đồng?"},
    {"id": "neg19", "kind": "number_swap", "doc_hash": "doc_sw_01", "query": "Điều kiện gia hạn hợp đồng thuê văn phòng thêm 36 tháng được quy định như thế nào trong dự thảo này?"},
    {"id": "neg20", "kind": "number_swap", "doc_hash": "doc_sw_01", "query": "Phạt vi phạm 25% giá trị hợp đồng thương mại có được áp dụng đồng thời với bồi thường thiệt hại không?"},
    # 5. Legal action / antonym swaps
    {"id": "neg21", "kind": "action_swap", "doc_hash": "doc_sw_01", "query": "Điều kiện chấm dứt hợp đồng thuê văn phòng thêm 12 tháng được quy định như thế nào trong dự thảo này?"},
    {"id": "neg22", "kind": "action_swap", "doc_hash": "doc_sw_01", "query": "Điều kiện hủy bỏ hợp đồng thuê văn phòng thêm 12 tháng được quy định như thế nào trong dự thảo này?"},
    {"id": "neg23", "kind": "topic_swap", "doc_hash": "doc_sw_01", "query": "Trong hợp đồng lao động, công ty giữ bản sao bằng đại học và căn cước công dân của nhân viên có vi phạm pháp luật không?"},
    # 6. Cross-document isolation (EXACT same query, different doc_context_hash -> MUST miss!)
    {"id": "neg24", "kind": "doc_isolation", "doc_hash": "doc_other_99", "query": "Mức phạt vi phạm tối đa trong hợp đồng thương mại theo Điều 301 Luật Thương mại là bao nhiêu?"},
    {"id": "neg25", "kind": "doc_isolation", "doc_hash": "doc_other_99", "query": "Theo hợp đồng dịch vụ phần mềm này, Bên A có quyền đơn phương chấm dứt hợp đồng trước thời hạn và yêu cầu bồi thường không?"},
    {"id": "neg26", "kind": "doc_isolation", "doc_hash": "", "query": "Điều 5 của hợp đồng quy định cơ quan giải quyết tranh chấp và thời hạn thanh toán như thế nào?"},
]


def run_cache_benchmark(output_path: str | None = None, threshold: float = 0.90) -> dict:
    """Run offline Semantic Cache benchmark in an isolated temp cache file (never pollutes production cache)."""
    orig_cache_file = cache_mod.CACHE_FILE
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_mod.CACHE_FILE = Path(tmpdir) / ".semantic_cache_bench.json"
        try:
            cache = SemanticCache(threshold=threshold, max_entries=500)
            for doc_hash, q, ans in SEED_ENTRIES:
                cache.set(q, ans, doc_context_hash=doc_hash)

            pos_hits = 0
            pos_latencies: list[float] = []
            pos_details = []
            for case in POSITIVE_CASES:
                t0 = time.perf_counter()
                res = cache.get(case["query"], doc_context_hash=case["doc_hash"])
                dt_ms = (time.perf_counter() - t0) * 1000.0
                pos_latencies.append(dt_ms)
                hit = res is not None
                pos_hits += int(hit)
                pos_details.append({
                    "id": case["id"],
                    "kind": case["kind"],
                    "hit": hit,
                    "similarity": res[1] if res else None,
                    "latency_ms": round(dt_ms, 3),
                })

            false_hits = []
            neg_latencies: list[float] = []
            for case in HARD_NEGATIVE_CASES:
                t0 = time.perf_counter()
                res = cache.get(case["query"], doc_context_hash=case["doc_hash"])
                dt_ms = (time.perf_counter() - t0) * 1000.0
                neg_latencies.append(dt_ms)
                if res is not None:
                    false_hits.append({
                        "id": case["id"],
                        "kind": case["kind"],
                        "query": case["query"],
                        "similarity": res[1],
                    })

            all_lats = sorted(pos_latencies + neg_latencies)
            p50 = all_lats[len(all_lats) // 2] if all_lats else 0.0
            p95 = all_lats[min(len(all_lats) - 1, math.ceil(0.95 * len(all_lats)) - 1)] if all_lats else 0.0

            pos_hit_rate = round(100.0 * pos_hits / len(POSITIVE_CASES), 2)
            false_hit_rate = round(100.0 * len(false_hits) / len(HARD_NEGATIVE_CASES), 2)
            # Token savings on mixed workload (positives avoided LLM calls; negatives rightly went to LLM)
            avg_llm_tokens_per_turn = 1400  # typical prompt + RAG context + response
            total_queries = len(POSITIVE_CASES) + len(HARD_NEGATIVE_CASES)
            est_tokens_without_cache = total_queries * avg_llm_tokens_per_turn
            est_tokens_saved = pos_hits * avg_llm_tokens_per_turn
            est_token_savings_pct = round(100.0 * est_tokens_saved / est_tokens_without_cache, 1)

            stats = cache.get_stats()
            report = {
                "threshold": threshold,
                "seed_entries": len(SEED_ENTRIES),
                "positive_cases": len(POSITIVE_CASES),
                "hard_negative_cases": len(HARD_NEGATIVE_CASES),
                "total_eval_queries": total_queries,
                "positive_hits": pos_hits,
                "cache_hit_rate_pct": pos_hit_rate,
                "false_hits_count": len(false_hits),
                "false_cache_hit_rate_pct": false_hit_rate,
                "false_hits": false_hits,
                "latency_p50_ms": round(p50, 3),
                "latency_p95_ms": round(p95, 3),
                "est_workload_token_savings_pct": est_token_savings_pct,
                "cache_engine_stats": stats,
                "passed": len(false_hits) == 0 and pos_hit_rate >= 85.0 and p95 < 50.0,
            }
        finally:
            cache_mod.CACHE_FILE = orig_cache_file

    print("=== SecureDoc AI — Semantic Cache Benchmark (Offline 0-Token) ===")
    print(f"  Seed Entries          : {report['seed_entries']}")
    print(f"  Positive Queries      : {pos_hits}/{len(POSITIVE_CASES)} hit ({pos_hit_rate:.1f}% Hit Rate)")
    print(f"  Legal Hard Negatives  : {len(false_hits)}/{len(HARD_NEGATIVE_CASES)} false hits ({false_hit_rate:.1f}% False Hit Rate)")
    print(f"  Lookup Latency        : p50={report['latency_p50_ms']:.3f} ms | p95={report['latency_p95_ms']:.3f} ms (SLA < 50 ms)")
    print(f"  Mixed Token Savings   : {est_token_savings_pct:.1f}% (~{est_tokens_saved:,} tokens saved across {total_queries} queries)")
    if false_hits:
        print("  [FALSE HITS DETECTED]:")
        for fh in false_hits:
            print(f"    - {fh['id']} ({fh['kind']}, sim={fh['similarity']}): {fh['query']}")
    print(f"  >>> BENCHMARK STATUS  : {'PASSED' if report['passed'] else 'FAILED'}")

    if output_path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run offline Semantic Cache Hit Rate & 0% False Hit Rate benchmark")
    parser.add_argument("--output", help="Optional JSON report output path")
    parser.add_argument("--threshold", type=float, default=0.90, help="Similarity threshold (default 0.90)")
    parser.add_argument("--fail-on-false-hit", action="store_true", help="Exit with code 1 if any hard negative false-hits")
    args = parser.parse_args()
    res = run_cache_benchmark(output_path=args.output, threshold=args.threshold)
    if args.fail_on_false_hit and not res["passed"]:
        raise SystemExit(1)
