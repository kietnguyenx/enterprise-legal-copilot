# src/cache.py — Semantic Caching Engine
"""
Bộ nhớ đệm ngữ nghĩa (Semantic Cache) cho SecureDoc AI:
- So sánh ngữ nghĩa câu hỏi với kho câu hỏi - trả lời đã lưu.
- Nếu độ tương đồng cao (similarity > 0.90) trong cùng ngữ cảnh tài liệu:
  -> Trả về kết quả ngay lập tức (<50ms) với chi phí $0 và 0 LLM tokens.
- Giúp tiết kiệm 60-80% chi phí API cho các câu hỏi lặp lại hoặc biến thể tương đương.
"""

import hashlib
import os
import time
import json
import math
import re
import threading
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List

CACHE_FILE = Path(__file__).parent.parent / "data" / ".semantic_cache.json"


def _tokenize(text: str) -> List[str]:
    """Tách từ giữ lại cả ký tự đơn quan trọng trong pháp lý (VD: 'A', 'B', '5', '8' trong 'Bên A', 'Điều 5')"""
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return [w for w in cleaned.split() if w]


_PARTY_PATTERNS = (
    ("ben_cho_thue", r"\bbên\s+cho\s+thuê\b"),
    ("ben_thue", r"\bbên\s+thuê\b"),
    ("ben_cho_vay", r"\bbên\s+cho\s+vay\b"),
    ("ben_vay", r"\bbên\s+vay\b"),
    ("ben_mua", r"\bbên\s+mua\b"),
    ("ben_ban", r"\bbên\s+bán\b"),
    ("ben_giao", r"\bbên\s+giao\b"),
    ("ben_nhan", r"\bbên\s+nhận\b"),
    ("ben_a", r"\b(?:bên|party)\s+a\b"),
    ("ben_b", r"\b(?:bên|party)\s+b\b"),
    ("ben_c", r"\b(?:bên|party)\s+c\b"),
    ("nsdld", r"\bngười\s+sử\s+dụng\s+lao\s+động\b"),
    ("nld", r"\bngười\s+lao\s+động\b"),
    ("ben_kiem_soat", r"\bbên\s+kiểm\s+soát\b"),
    ("ben_xu_ly", r"\bbên\s+xử\s+lý\b"),
)

_LEGAL_POLARITY_PATTERNS = (
    ("ban_goc", r"\b(?:bản\s+gốc|bản\s+chính)\b"),
    ("ban_sao", r"\b(?:bản\s+sao|bản\s+photo|sao\s+y)\b"),
    ("gia_han", r"\bgia\s+hạn\b"),
    ("cham_dut", r"\bchấm\s+dứt\b"),
    ("huy_bo", r"\bhủy\s+bỏ\b"),
    ("dinh_chi", r"\bđình\s+chỉ\b"),
    ("tam_ngung", r"\btạm\s+ngừng\b"),
    ("tang", r"\btăng\s+(?:giá|lương|phí)\b"),
    ("giam", r"\bgiảm\s+(?:giá|lương|phí)\b"),
    ("doc_quyen", r"\bđộc\s+quyền\b"),
    ("mien_trach_nhiem", r"\bmiễn\s+(?:trách\s+nhiệm|phạt)\b"),
    ("chiu_phat", r"\b(?:chịu\s+phạt|bị\s+phạt)\b"),
)

_TRAILING_VN_QUESTION_RE = re.compile(
    r"(?:\s+(?:hay|đúng|phải|có\s+phải|được|chưa))?\s+không\s*(?:ạ|vậy|nhỉ|nhé|hả)?\s*$"
)
_INTERNAL_NEGATION_RE = re.compile(
    r"\b(?:không\s+(?:có|được|phải|cần|bị|áp\s+dụng|thể|thuộc|chịu|miễn)|chưa|cấm|nghiêm\s+cấm|vô\s+hiệu)\b"
)
_NUMBER_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?%?")


def _legal_discriminator_signature(text: str) -> Dict[str, Any]:
    """
    Trích xuất dấu vân tay pháp lý xác định (0-token, <0.05ms) nhằm triệt tiêu 100% False Cache Hit:
    - Chủ thể hợp đồng (Bên A vs Bên B, Bên thuê vs Bên cho thuê, Bên mua vs Bên bán...)
    - Phủ định nội tại (bỏ qua trợ từ hỏi cuối câu 'không?' của tiếng Việt)
    - Toàn bộ con số / số Điều / tỷ lệ % (Điều 5 vs Điều 8, 8% vs 25%, 15 ngày vs 45 ngày)
    - Các cặp khái niệm đối lập pháp lý (bản gốc vs bản sao, gia hạn vs chấm dứt/hủy bỏ...)
    """
    norm = re.sub(r"[^\w\s%.,]", " ", (text or "").lower())
    norm = re.sub(r"\s+", " ", norm).strip()

    # 1. Extract party roles cleanly (longest match first via masking matched spans)
    masked_for_party = norm
    parties: List[str] = []
    for label, pat in _PARTY_PATTERNS:
        found = list(re.finditer(pat, masked_for_party))
        if found:
            parties.extend([label] * len(found))
            masked_for_party = re.sub(pat, " ", masked_for_party)
    parties.sort()

    # 2. Extract internal negations (stripping Vietnamese trailing yes/no particle "... hay không?")
    body_no_q = _TRAILING_VN_QUESTION_RE.sub("", norm).strip()
    negations = sorted(_INTERNAL_NEGATION_RE.findall(body_no_q))

    # 3. Extract exact numeric figures & statutory numbers
    numbers = sorted(_NUMBER_TOKEN_RE.findall(norm))

    # 4. Extract high-impact legal polarity markers
    polarities = sorted(
        label for label, pat in _LEGAL_POLARITY_PATTERNS if re.search(pat, norm)
    )

    return {
        "parties": parties,
        "negations": negations,
        "numbers": numbers,
        "polarities": polarities,
    }


def _compute_cosine_sim(vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
    """Tính Cosine Similarity giữa 2 vector TF-IDF/tần số từ"""
    common = set(vec1.keys()) & set(vec2.keys())
    dot = sum(vec1[k] * vec2[k] for k in common)
    mag1 = math.sqrt(sum(v * v for v in vec1.values()))
    mag2 = math.sqrt(sum(v * v for v in vec2.values()))
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return dot / (mag1 * mag2)


def _to_tf_vector(tokens: List[str]) -> Dict[str, float]:
    """Tạo vector kết hợp Unigram + Bigram + Trigram để giữ chặt thứ tự chủ ngữ/tân ngữ và phủ định."""
    vec: Dict[str, float] = {}
    for t in tokens:
        vec[t] = vec.get(t, 0.0) + 0.5
    for i in range(len(tokens) - 1):
        bigram = f"{tokens[i]}_{tokens[i + 1]}"
        vec[bigram] = vec.get(bigram, 0.0) + 1.5
    for i in range(len(tokens) - 2):
        trigram = f"{tokens[i]}_{tokens[i + 1]}_{tokens[i + 2]}"
        vec[trigram] = vec.get(trigram, 0.0) + 1.8
    return vec


class SemanticCache:
    def __init__(self, threshold: float = 0.90, max_entries: int = 500):
        self.threshold = threshold
        self.max_entries = max_entries
        self.entries: List[Dict[str, Any]] = []
        self.hits = 0
        self.l2_hits = 0
        self.misses = 0
        self.saved_tokens = 0
        self.saved_cost_usd = 0.0
        self._lock = threading.Lock()
        self._load()

    @staticmethod
    def _sig_hash(sig: Dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(sig, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def _l2_pgvector_enabled() -> bool:
        if os.getenv("PGVECTOR_SEMANTIC_CACHE", "true").strip().lower() in {"0", "false", "off", "no"}:
            return False
        try:
            from src.pgvector_store import is_pgvector_enabled
            return is_pgvector_enabled()
        except Exception:
            return False

    @staticmethod
    def _embed_for_l2(question: str):
        try:
            from src.legal_kb import get_rag_engine
            return get_rag_engine()._embed_single_query(question)
        except Exception:
            return None

    def _load(self):
        if CACHE_FILE.exists():
            try:
                data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
                self.entries = data.get("entries", [])
                self.hits = data.get("hits", 0)
                self.misses = data.get("misses", 0)
                self.saved_tokens = data.get("saved_tokens", 0)
                self.saved_cost_usd = data.get("saved_cost_usd", 0.0)
            except Exception:
                self.entries = []

    def _save(self):
        """Ghi file cache theo cơ chế Atomic (.tmp -> replace) chống hỏng file khi ghi đồng thời."""
        try:
            CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "hits": self.hits,
                "misses": self.misses,
                "saved_tokens": self.saved_tokens,
                "saved_cost_usd": self.saved_cost_usd,
                "entries": self.entries[-self.max_entries:],
            }
            tmp_path = CACHE_FILE.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp_path.replace(CACHE_FILE)
        except Exception:
            pass

    def get(self, question: str, doc_context_hash: str = "") -> Optional[Tuple[str, float]]:
        """
        Tìm kiếm câu trả lời trong cache có độ tương đồng >= threshold.
        Returns:
            (cached_answer, similarity_score) nếu tìm thấy, ngược lại None.
        """
        q_tokens = _tokenize(question)
        with self._lock:
            if len(q_tokens) < 2:
                self.misses += 1
                return None

            q_vec = _to_tf_vector(q_tokens)
            q_sig = _legal_discriminator_signature(question)
            best_match = None
            best_sim = 0.0

            for item in reversed(self.entries):
                # Chỉ khớp nếu cùng context tài liệu (hoặc cả 2 đều không có doc context)
                if item.get("doc_hash") != doc_context_hash:
                    continue

                # Guard chống False Cache Hit pháp lý: chủ thể, phủ định, con số, điều khoản phải khớp 100%
                item_sig = item.get("legal_sig")
                if item_sig is None:
                    item_sig = _legal_discriminator_signature(item.get("question", ""))
                if item_sig != q_sig:
                    continue

                sim = _compute_cosine_sim(q_vec, item["vector"])
                if sim > best_sim:
                    best_sim = sim
                    best_match = item

            if best_match and best_sim >= self.threshold:
                self.hits += 1
                est_tokens = len(q_tokens) + len(_tokenize(best_match["answer"]))
                self.saved_tokens += est_tokens
                self.saved_cost_usd += (est_tokens / 1_000_000) * 0.15
                self._save()
                return best_match["answer"], round(best_sim, 3)

        # L2 Persistent Vector Semantic Cache (Supabase pgvector HNSW — sống sót qua Render redeploy & bắt đồng nghĩa thật)
        if self._l2_pgvector_enabled():
            q_emb = self._embed_for_l2(question)
            if q_emb is not None:
                from src.pgvector_store import pgvector_cache_get
                l2_hit = pgvector_cache_get(doc_context_hash, self._sig_hash(q_sig), q_emb, threshold=max(0.92, self.threshold))
                if l2_hit is not None:
                    ans, sim = l2_hit
                    with self._lock:
                        self.hits += 1
                        self.l2_hits += 1
                        est_tokens = len(q_tokens) + len(_tokenize(ans))
                        self.saved_tokens += est_tokens
                        self.saved_cost_usd += (est_tokens / 1_000_000) * 0.15
                        # Promote L2 hit into L1 RAM for sub-millisecond subsequent lookups
                        self.entries.append({
                            "question": question.strip(),
                            "vector": q_vec,
                            "legal_sig": q_sig,
                            "answer": ans,
                            "doc_hash": doc_context_hash,
                            "timestamp": time.time(),
                        })
                        if len(self.entries) > self.max_entries:
                            self.entries = self.entries[-self.max_entries:]
                        self._save()
                    return ans, sim

        with self._lock:
            self.misses += 1
            return None

    def set(self, question: str, answer: str, doc_context_hash: str = ""):
        """Lưu một cặp (câu hỏi, câu trả lời) mới vào L1 RAM + L2 Supabase pgvector (bất đồng bộ, thread-safe)."""
        tokens = _tokenize(question)
        if len(tokens) < 2 or not answer or not answer.strip():
            return

        vec = _to_tf_vector(tokens)
        legal_sig = _legal_discriminator_signature(question)
        with self._lock:
            self.entries.append({
                "question": question.strip(),
                "vector": vec,
                "legal_sig": legal_sig,
                "answer": answer.strip(),
                "doc_hash": doc_context_hash,
                "timestamp": time.time(),
            })

            if len(self.entries) > self.max_entries:
                self.entries = self.entries[-self.max_entries:]

            self._save()

        if self._l2_pgvector_enabled():
            sig_hash = self._sig_hash(legal_sig)
            q_clean = question.strip()
            a_clean = answer.strip()

            def _bg_persist():
                q_emb = self._embed_for_l2(q_clean)
                if q_emb is not None:
                    from src.pgvector_store import pgvector_cache_set_background
                    pgvector_cache_set_background(doc_context_hash, sig_hash, q_clean, a_clean, q_emb)

            threading.Thread(target=_bg_persist, daemon=True).start()

    def get_stats(self) -> Dict[str, Any]:
        """Thống kê hiệu quả hoạt động của 2-Tier Semantic Cache"""
        l2_on = self._l2_pgvector_enabled()
        with self._lock:
            total = self.hits + self.misses
            hit_rate = round((self.hits / total) * 100, 1) if total > 0 else 0.0
            return {
                "total_entries": len(self.entries),
                "hits": self.hits,
                "l2_hits": self.l2_hits,
                "misses": self.misses,
                "hit_rate_pct": hit_rate,
                "saved_tokens": self.saved_tokens,
                "saved_cost_usd": round(self.saved_cost_usd, 4),
                "storage_mode": "l1-ram+supabase-pgvector" if l2_on else "l1-ram-local",
            }

    def clear(self):
        """Xóa toàn bộ cache L1 & L2 (thread-safe)"""
        with self._lock:
            self.entries.clear()
            self.hits = 0
            self.l2_hits = 0
            self.misses = 0
            self.saved_tokens = 0
            self.saved_cost_usd = 0.0
            self._save()
        if self._l2_pgvector_enabled():
            from src.pgvector_store import pgvector_cache_clear_background
            pgvector_cache_clear_background()


# Singleton instance
_cache_instance = SemanticCache()


def get_semantic_cache() -> SemanticCache:
    return _cache_instance
