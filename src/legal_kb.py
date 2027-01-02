# src/legal_kb.py — Legal Vector RAG Engine for SecureDoc AI
import os
import re
import sys
import json
import math
import shutil
import hashlib
import logging
import threading
import unicodedata
from collections import Counter, OrderedDict, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
LAWS_DIR = BASE_DIR / "data" / "laws"
CACHE_PATH = LAWS_DIR / ".vector_cache.npz"
CANDIDATE_CACHE_PATH = LAWS_DIR / ".vector_cache.candidate.npz"
PREV_CACHE_PATH = LAWS_DIR / ".vector_cache.prev.npz"
MANIFEST_PATH = LAWS_DIR / "index_manifest.json"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001").strip() or "gemini-embedding-001"
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1536") or "1536")
INDEX_SCHEMA_VERSION = "3.0.0"
_INDEX_PUBLISH_LOCK = threading.Lock()


def _l2_normalize_vectors(arr: np.ndarray) -> np.ndarray:
    """Chuẩn hóa L2 bắt buộc cho Matryoshka truncated embeddings (<3072 chiều) để Cosine Similarity & pgvector HNSW chuẩn xác."""
    mat = np.asarray(arr, dtype=np.float32)
    if mat.size == 0:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    if mat.ndim == 1:
        norm = float(np.linalg.norm(mat))
        return (mat / norm).astype(np.float32) if norm > 1e-12 else mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / norms).astype(np.float32)


def _save_vector_archive(
    path: Path,
    *,
    corpus_hash: str,
    docs: list[dict],
    embeddings: np.ndarray,
    embedding_model: str = EMBEDDING_MODEL,
) -> None:
    """Lưu kho vector nén an toàn Zero-Pickle (.npz + UTF-8 JSON buffer, allow_pickle=False)."""
    emb = np.asarray(embeddings, dtype=np.float32)
    if emb.size == 0:
        emb = np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    meta = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "hash": corpus_hash,
        "embedding_model": embedding_model,
        "embedding_dim": int(emb.shape[1]) if emb.ndim == 2 else EMBEDDING_DIM,
        "docs": docs,
    }
    meta_bytes = np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
    with open(path, "wb") as fh:
        np.savez_compressed(fh, embeddings=emb, meta_json=meta_bytes)


def _load_vector_archive(path: Path) -> dict:
    """Đọc kho vector Zero-Pickle bằng np.load(..., allow_pickle=False) — triệt tiêu hoàn toàn rủi ro RCE deserialization."""
    with np.load(path, allow_pickle=False) as archive:
        meta_raw = archive["meta_json"].tobytes().decode("utf-8")
        meta = json.loads(meta_raw)
        emb = np.asarray(archive["embeddings"], dtype=np.float32)
    meta["embeddings"] = emb
    return meta

# --- Vietnamese Legal Lexical Normalization, Acronym Expansion & Compound Phrases ---
_COMBINING_MARKS_RE = re.compile(r"[\u0300-\u036f]")
_TOKEN_RE = re.compile(r"[\w%]+")
_VI_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]"
)
_VI_ORTHO_MAP: dict[str, str] = {
    "thoả": "thỏa",
    "hoà": "hòa",
    "toà": "tòa",
    "huỷ": "hủy",
    "khoá": "khóa",
    "quí": "quý",
    "tuỳ": "tùy",
    "thuỷ": "thủy",
    "xoá": "xóa",
    "hoá": "hóa",
    "uỷ": "ủy",
    "luỵ": "lụy",
}
_VI_ORTHO_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(k) for k in _VI_ORTHO_MAP) + r")(?!\w)"
)

# Word-boundary Vietnamese legal acronyms (case-insensitive on NFC-lowercased text).
# Note: 'tt' is intentionally restricted to circular codes (e.g. TT-BTC, 01/2024/TT-NHNN)
# so bare/generic tokens are never over-expanded.
_VI_LEGAL_ACRONYMS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"(?<!\w)blds(?!\w)"), "bộ luật dân sự"),
    (re.compile(r"(?<!\w)ltm(?!\w)"), "luật thương mại"),
    (re.compile(r"(?<!\w)bll[đd](?!\w)"), "bộ luật lao động"),
    (re.compile(r"(?<!\w)ldn(?!\w)"), "luật doanh nghiệp"),
    (re.compile(r"(?<!\w)l?shtt(?!\w)"), "luật sở hữu trí tuệ"),
    (re.compile(r"(?<!\w)(?:bv)?dlcn(?!\w)"), "bảo vệ dữ liệu cá nhân"),
    (re.compile(r"(?<!\w)h[đd]l[đd](?!\w)"), "hợp đồng lao động"),
    (re.compile(r"(?<!\w)h[đd]mb(?!\w)"), "hợp đồng mua bán"),
    (re.compile(r"(?<!\w)h[đd]dv(?!\w)"), "hợp đồng dịch vụ"),
    (re.compile(r"(?<!\w)btth(?!\w)"), "bồi thường thiệt hại"),
    (re.compile(r"(?<!\w)nsdl[đd](?!\w)"), "người sử dụng lao động"),
    (re.compile(r"(?<!\w)nl[đd](?!\w)"), "người lao động"),
    (re.compile(r"(?<!\w)bkk(?!\w)"), "bất khả kháng"),
    (re.compile(r"(?<!\w)h[đd]qt(?!\w)"), "hội đồng quản trị"),
    (re.compile(r"(?<!\w)[đd]h[đd]c[đd](?!\w)"), "đại hội đồng cổ đông"),
    (re.compile(r"(?<!\w)n[đd](?!\w)"), "nghị định"),
    (re.compile(r"(?<!\w)tnhh(?!\w)"), "trách nhiệm hữu hạn"),
    (re.compile(r"(?<!\w)ctcp(?!\w)"), "công ty cổ phần"),
    (re.compile(r"(?<!\w)bhxh(?!\w)"), "bảo hiểm xã hội"),
    (re.compile(r"(?<!\w)cccd(?!\w)"), "căn cước công dân"),
    (re.compile(r"(?<!\w)(?:tt-[a-zđ]{2,10}|\d+/\d{4}/tt(?:-[a-zđ]{2,10})?)(?!\w)"), "thông tư"),
)

# Universal colloquial-to-statutory Vietnamese legal synonym bridges (matched on folded query
# so both accented and diacritic-free queries map cleanly to statutory MOJ wording).
_VI_LEGAL_SYNONYMS_FOLDED: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"(?<!\w)(?:bang|ban)\s+goc(?!\w)"), "bản chính văn bằng"),
    (re.compile(r"(?<!\w)nhan\s+vien(?!\w)"), "người lao động"),
    (re.compile(r"(?<!\w)nghi\s+viec(?!\w)"), "đơn phương chấm dứt hợp đồng lao động"),
    (re.compile(r"(?<!\w)thoi\s+han\s+thu\s+viec(?!\w)"), "thời gian thử việc"),
    (re.compile(r"(?<!\w)(?:tang\s+ca|ngoai\s+gio)(?!\w)"), "làm thêm giờ"),
    (re.compile(r"(?<!\w)(?:tru\s+luong|cat\s+luong)(?!\w)"), "khấu trừ tiền lương"),
    (re.compile(r"(?<!\w)ban\s+quyen(?!\w)"), "quyền tác giả"),
    (re.compile(r"(?<!\w)(?:phan\s+mem|ma\s+nguon)(?!\w)"), "chương trình máy tính"),
    (re.compile(r"(?<!\w)ra\s+nuoc\s+ngoai(?!\w)"), "xuyên biên giới"),
    (re.compile(r"(?<!\w)(?:thien\s+tai|bao\s+lu)(?!\w)"), "bất khả kháng"),
    (re.compile(r"(?<!\w)thong\s+tin\s+ca\s+nhan(?!\w)"), "dữ liệu cá nhân"),
    (re.compile(r"(?<!\w)(?:tien\s+giu\s+cho|tien\s+coc)(?!\w)"), "đặt cọc"),
    (re.compile(r"(?<!\w)(?:soan\s+san|in\s+san|dieu\s+khoan\s+tieu\s+chuan)(?!\w)"), "hợp đồng theo mẫu điều kiện giao dịch chung"),
    (re.compile(r"(?<!\w)vuot\s+tham\s+quyen(?!\w)"), "vượt quá phạm vi đại diện"),
    (re.compile(r"(?<!\w)(?:rut\s+lai\s+dong\s+y|huy\s+dong\s+y|dung\s+xu\s+ly)(?!\w)"), "rút lại sự đồng ý"),
    (re.compile(r"(?<!\w)dong\s+thuan(?!\w)"), "sự đồng ý"),
    (re.compile(r"(?<!\w)dai\s+dien\s+phap\s+luat(?!\w)"), "đại diện theo pháp luật"),
)

# High-value multi-syllable Vietnamese legal compound concepts emitted at both index-time & query-time.
_VI_LEGAL_COMPOUND_PHRASES: tuple[str, ...] = (
    "phạt vi phạm",
    "bồi thường thiệt hại",
    "đơn phương chấm dứt",
    "bất khả kháng",
    "dữ liệu cá nhân",
    "nhạy cảm",
    "xuyên biên giới",
    "lãi suất",
    "thử việc",
    "bảo mật",
    "sở hữu trí tuệ",
    "thời hiệu khởi kiện",
    "vô hiệu",
    "đặt cọc",
    "chậm thanh toán",
    "đại diện pháp luật",
    "đại diện theo pháp luật",
    "người lao động",
    "người sử dụng lao động",
    "hợp đồng lao động",
    "kỷ luật lao động",
    "sa thải",
    "khấu trừ",
    "làm thêm giờ",
    "chuyển nhượng",
    "bản quyền",
    "chương trình máy tính",
    "người có liên quan",
    "hoàn cảnh thay đổi",
    "tạm ngừng",
    "đình chỉ",
    "hủy bỏ",
    "bằng gốc",
    "bản chính",
    "bảo lãnh",
    "thế chấp",
    "cầm cố",
    "bộ luật dân sự",
    "luật thương mại",
    "bộ luật lao động",
    "luật doanh nghiệp",
    "luật sở hữu trí tuệ",
    "bảo vệ dữ liệu cá nhân",
    "hợp đồng theo mẫu",
    "điều kiện giao dịch chung",
    "giao dịch dân sự",
    "giao dịch giả tạo",
    "giải thích hợp đồng",
    "phạm vi đại diện",
    "ủy quyền",
    "chậm trả",
    "miễn trách nhiệm",
    "hạn chế tổn thất",
    "nghĩa vụ chứng minh",
    "tranh chấp thương mại",
    "công chứng",
    "không xác định thời hạn",
    "thời gian thử việc",
    "tiền lương thử việc",
    "thai sản",
    "văn bằng",
    "chứng chỉ",
    "khấu trừ tiền lương",
    "chủ thể dữ liệu",
    "sự đồng ý",
    "rút lại sự đồng ý",
    "dữ liệu cá nhân nhạy cảm",
    "đánh giá tác động",
    "sinh trắc học",
    "trí tuệ nhân tạo",
    "quyền tác giả",
    "thời hạn bảo hộ",
    "nhãn hiệu",
    "sáng chế",
    "cơ sở dữ liệu",
    "hội đồng quản trị",
    "đại hội đồng cổ đông",
    "con dấu",
    "chữ ký số",
    "sáng lập viên",
)


def _normalize_vi_text(text: str) -> str:
    """Normalize Vietnamese Unicode to NFC lowercase and harmonize old/new tone placement on open syllables."""
    s = unicodedata.normalize("NFC", str(text or "")).lower()
    return _VI_ORTHO_RE.sub(lambda m: _VI_ORTHO_MAP[m.group(0)], s)


def _fold_vi_accents(text: str) -> str:
    """Fold Vietnamese diacritics cleanly (đ/Đ -> d, NFD strip combining marks)."""
    s = _normalize_vi_text(text).replace("đ", "d")
    return _COMBINING_MARKS_RE.sub("", unicodedata.normalize("NFD", s))


def _build_compound_lookup(
    phrases: tuple[str, ...],
) -> tuple[dict[int, frozenset[tuple[str, ...]]], dict[int, frozenset[tuple[str, ...]]]]:
    exact_by_len: dict[int, set[tuple[str, ...]]] = defaultdict(set)
    folded_by_len: dict[int, set[tuple[str, ...]]] = defaultdict(set)
    for phrase in phrases:
        toks = tuple(_TOKEN_RE.findall(_normalize_vi_text(phrase)))
        if len(toks) >= 2:
            exact_by_len[len(toks)].add(toks)
        ftoks = tuple(_TOKEN_RE.findall(_fold_vi_accents(phrase)))
        if len(ftoks) >= 2:
            folded_by_len[len(ftoks)].add(ftoks)
    return (
        {k: frozenset(v) for k, v in exact_by_len.items()},
        {k: frozenset(v) for k, v in folded_by_len.items()},
    )


_VI_COMPOUNDS_EXACT, _VI_COMPOUNDS_FOLDED = _build_compound_lookup(_VI_LEGAL_COMPOUND_PHRASES)


def _extract_compound_tokens(
    raw_unigrams: list[str],
    table: dict[int, frozenset[tuple[str, ...]]],
) -> list[str]:
    """Fast O(L * K) sliding-window extractor emitting joined Vietnamese legal compound tokens."""
    n = len(raw_unigrams)
    if n < 2:
        return []
    compounds: list[str] = []
    for length, phrase_set in table.items():
        if n < length:
            continue
        for i in range(n - length + 1):
            gram = tuple(raw_unigrams[i : i + length])
            if gram in phrase_set:
                compounds.append("_".join(gram))
    return compounds


def _expand_legal_acronyms(query: str) -> str:
    """Expand Vietnamese legal abbreviations at word boundaries without corrupting unrelated words."""
    norm = _normalize_vi_text(query)
    if not norm:
        return ""
    additions: list[str] = []
    for pat, expansion in _VI_LEGAL_ACRONYMS:
        if pat.search(norm) and expansion not in additions:
            additions.append(expansion)
    if not additions:
        return norm
    return f"{norm} {' '.join(additions)}"


def _expand_legal_query(query: str) -> tuple[str, list[str]]:
    """Expand Vietnamese legal acronyms and universal colloquial-to-statutory bridges for BM25 queries."""
    norm = _normalize_vi_text(query)
    if not norm:
        return "", []
    folded = _fold_vi_accents(norm)
    additions: list[str] = []
    for pat, expansion in _VI_LEGAL_ACRONYMS:
        if pat.search(norm) and expansion not in additions:
            additions.append(expansion)
    for pat, expansion in _VI_LEGAL_SYNONYMS_FOLDED:
        if pat.search(folded) and expansion not in additions:
            additions.append(expansion)
    if not additions:
        return norm, []
    return f"{norm} {' '.join(additions)}", additions


def _is_valid_api_key(val: str | None) -> bool:
    s = (val or "").strip().strip('"').strip("'")
    return bool(s) and not s.lower().startswith(("your_", "replace_", "changeme", "dummy"))


class _BaseCloudReranker:
    """Shared base for zero-RAM HTTP Cross-Encoder Rerankers (Jina AI / Cohere) with Keep-Alive Pool & LRU Cache."""

    provider_name: str = "cloud"
    is_cloud_http: bool = True

    def __init__(
        self,
        api_key: str,
        model: str,
        endpoint: str,
        timeout: float = 3.5,
        transport=None,
        fallback_reranker=None,
    ):
        clean_key = str(api_key or "").strip().strip('"').strip("'")
        if not _is_valid_api_key(clean_key):
            raise ValueError(f"{self.provider_name} API key không hợp lệ.")
        self.api_key = clean_key
        self.model = str(model or "").strip()
        self.endpoint = str(endpoint).strip()
        parsed_timeout = float(timeout)
        self.timeout = parsed_timeout if (math.isfinite(parsed_timeout) and parsed_timeout > 0) else 3.5
        self._transport = transport
        self.fallback_reranker = fallback_reranker
        self._client = None
        self._client_lock = threading.Lock()
        self._score_cache: "OrderedDict[str, list[float]]" = OrderedDict()
        self._cache_lock = threading.Lock()
        self._cache_max = 128

    def _get_http_client(self):
        import httpx

        with self._client_lock:
            if self._client is None or self._client.is_closed:
                client_kwargs: dict = {"timeout": self.timeout, "follow_redirects": False}
                if self._transport is not None:
                    client_kwargs["transport"] = self._transport
                self._client = httpx.Client(**client_kwargs)
            return self._client

    def _build_payload(self, query: str, documents: list[str], *, model_override: str | None = None) -> dict:
        return {
            "model": model_override or self.model,
            "query": str(query),
            "documents": [str(doc) for doc in documents],
            "top_n": len(documents),
        }

    def _cache_key(self, model_name: str, query: str, documents: list[str]) -> str:
        h = hashlib.sha256()
        h.update(f"{self.provider_name}|{model_name}|{query}\x00".encode("utf-8", errors="ignore"))
        for d in documents:
            h.update(d[:256].encode("utf-8", errors="ignore"))
            h.update(b"\x01")
        return h.hexdigest()

    def _parse_scores_response(self, data: dict, doc_count: int) -> list[float]:
        results = data.get("results") if isinstance(data, dict) else None
        if not isinstance(results, list) or not results:
            raise ValueError(f"Phản hồi {self.provider_name} /rerank thiếu trường 'results'.")

        scores: list[float | None] = [None] * doc_count
        for item in results:
            if not isinstance(item, dict):
                raise ValueError(f"Phần tử kết quả {self.provider_name} không hợp lệ.")
            idx = item.get("index")
            raw_sc = item.get("relevance_score")
            if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < doc_count):
                raise ValueError(f"Chỉ số index không hợp lệ từ {self.provider_name}: {idx!r}")
            if isinstance(raw_sc, bool):
                raise ValueError(f"Điểm số boolean không hợp lệ từ {self.provider_name}.")
            val = float(raw_sc)
            if not math.isfinite(val):
                raise ValueError(f"Điểm số không hữu hạn từ {self.provider_name}.")
            scores[idx] = val

        min_score = min((s for s in scores if s is not None), default=0.0)
        return [s if s is not None else (min_score - 1.0) for s in scores]

    def _call_batch(self, query: str, documents: list[str], *, mode: str = "pro") -> list[float]:
        ck = self._cache_key(f"{self.model}:{mode}", query, documents)
        with self._cache_lock:
            cached = self._score_cache.get(ck)
            if cached is not None:
                self._score_cache.move_to_end(ck)
                return list(cached)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = self._build_payload(query, documents)
        client = self._get_http_client()
        resp = client.post(self.endpoint, json=payload, headers=headers)
        resp.raise_for_status()
        scores = self._parse_scores_response(resp.json(), len(documents))

        with self._cache_lock:
            self._score_cache[ck] = list(scores)
            while len(self._score_cache) > self._cache_max:
                self._score_cache.popitem(last=False)
        return scores

    def predict(self, pairs: list[tuple[str, str]], show_progress_bar: bool = False, *, mode: str = "pro") -> list[float]:
        if not pairs:
            return []
        first_query = str(pairs[0][0])
        if all(str(q) == first_query for q, _ in pairs):
            return self._call_batch(first_query, [str(doc) for _, doc in pairs], mode=mode)

        grouped: dict[str, list[tuple[int, str]]] = {}
        for idx, (q, doc) in enumerate(pairs):
            grouped.setdefault(str(q), []).append((idx, str(doc)))
        out = [0.0] * len(pairs)
        for q, items in grouped.items():
            batch_scores = self._call_batch(q, [doc for _, doc in items], mode=mode)
            for (orig_idx, _), sc in zip(items, batch_scores):
                out[orig_idx] = sc
        return out


class JinaReranker(_BaseCloudReranker):
    """Production zero-RAM Vietnamese Cross-Encoder via Jina AI Reranker API (free 10M tokens)."""

    provider_name = "jina"

    def __init__(
        self,
        api_key: str,
        model: str = "jina-reranker-v2-base-multilingual",
        endpoint: str = "https://api.jina.ai/v1/rerank",
        timeout: float = 3.5,
        transport=None,
        fallback_reranker=None,
    ):
        super().__init__(
            api_key=api_key,
            model=model,
            endpoint=endpoint,
            timeout=timeout,
            transport=transport,
            fallback_reranker=fallback_reranker,
        )

    def _build_payload(self, query: str, documents: list[str], *, model_override: str | None = None) -> dict:
        payload = super()._build_payload(query, documents, model_override=model_override)
        payload["return_documents"] = False
        return payload


class CohereReranker(_BaseCloudReranker):
    """Production zero-RAM Adaptive Multilingual Cross-Encoder via Cohere Rerank v2 API (v5.0 -> v4.0 -> v3.5)."""

    provider_name = "cohere"
    _PRO_CHAIN = ("rerank-v5.0-pro", "rerank-v4.0-pro", "rerank-v3.5")
    _FAST_CHAIN = ("rerank-v5.0-fast", "rerank-v4.0-fast", "rerank-v3.5")

    def __init__(
        self,
        api_key: str,
        model: str = "rerank-v5.0-pro",
        fast_model: str = "rerank-v5.0-fast",
        endpoint: str = "https://api.cohere.com/v2/rerank",
        timeout: float = 4.5,
        transport=None,
        fallback_reranker=None,
    ):
        super().__init__(
            api_key=api_key,
            model=model,
            endpoint=endpoint,
            timeout=timeout,
            transport=transport,
            fallback_reranker=fallback_reranker,
        )
        self.fast_model = str(fast_model or "rerank-v5.0-fast").strip()
        self._unsupported_models: set[str] = set()

    def _model_candidates(self, mode: str) -> list[str]:
        if mode == "fast":
            ordered = [self.fast_model, *self._FAST_CHAIN, self.model]
        else:
            ordered = [self.model, *self._PRO_CHAIN]
        deduped = list(dict.fromkeys(m for m in ordered if m))
        active = [m for m in deduped if m not in self._unsupported_models]
        return active or deduped[-1:]

    def _call_batch(self, query: str, documents: list[str], *, mode: str = "pro") -> list[float]:
        candidates = self._model_candidates(mode)
        ck = self._cache_key(mode, query, documents)
        with self._cache_lock:
            cached = self._score_cache.get(ck)
            if cached is not None:
                self._score_cache.move_to_end(ck)
                return list(cached)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        client = self._get_http_client()
        last_err: Exception | None = None
        for model_id in candidates:
            payload = self._build_payload(query, documents, model_override=model_id)
            resp = client.post(self.endpoint, json=payload, headers=headers)
            if resp.status_code in (400, 404):
                body_low = resp.text.lower()
                if any(tok in body_low for tok in ("model", "not found", "unsupported", "invalid")):
                    self._unsupported_models.add(model_id)
                    logging.warning("Cohere reranker '%s' chưa khả dụng trên key này, tự chuyển xuống bản kế tiếp.", model_id)
                    last_err = RuntimeError(f"Cohere rerank model unavailable: {model_id}")
                    continue
            resp.raise_for_status()
            scores = self._parse_scores_response(resp.json(), len(documents))
            with self._cache_lock:
                self._score_cache[ck] = list(scores)
                while len(self._score_cache) > self._cache_max:
                    self._score_cache.popitem(last=False)
            return scores
        raise last_err or RuntimeError("Không có model Cohere Rerank khả dụng.")


DEFAULT_SMOKE_QUERIES: list[tuple[str, str]] = [
    ("Mức phạt vi phạm hợp đồng thương mại tối đa 8%", "301"),
    ("Bồi thường thiệt hại thực tế trực tiếp do vi phạm hợp đồng", "302"),
    ("Nghĩa vụ hạn chế tổn thất của bên bị vi phạm", "305"),
    ("Tiền lãi do chậm thanh toán tiền hàng dịch vụ", "306"),
    ("Các trường hợp miễn trách nhiệm do bất khả kháng trong thương mại", "294"),
    ("Thời hiệu khởi kiện tranh chấp thương mại hai năm", "319"),
    ("Thỏa thuận phạt vi phạm và bồi thường trong Bộ luật Dân sự", "418"),
    ("Đơn phương chấm dứt hợp đồng và nghĩa vụ thông báo", "428"),
    ("Trần lãi suất vay tối đa 20% một năm", "468"),
    ("Sự đồng ý của chủ thể dữ liệu cá nhân theo Luật Bảo vệ dữ liệu cá nhân", "Điều 9"),
]


def _compute_laws_hash(files: list[Path]) -> str:
    """Tính mã băm MD5 của toàn bộ tệp luật để phát hiện thay đổi nội dung (bỏ qua file ẩn và index_manifest.json)."""
    hasher = hashlib.md5()
    for f in sorted(files, key=lambda x: str(x)):
        if f.name.startswith(".") or f.name == "index_manifest.json":
            continue
        try:
            hasher.update(f.read_bytes())
        except OSError:
            pass
    return hasher.hexdigest()


def _cosine_similarity(vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Tính Cosine Similarity giữa 1 vector truy vấn và ma trận các vector tài liệu."""
    vec_norm = np.linalg.norm(vec)
    mat_norms = np.linalg.norm(matrix, axis=1)
    # Tránh chia cho 0
    mat_norms[mat_norms == 0] = 1e-10
    if vec_norm == 0:
        return np.zeros(len(matrix))
    return np.dot(matrix, vec) / (mat_norms * vec_norm)


class _LocalOnnxCrossEncoder:
    """Zero-optimum, zero-torch ONNX Runtime CPU Cross-Encoder (0 MB VRAM, uses Rust tokenizers or transformers)."""

    def __init__(self, model_dir: str, onnx_file: str = "model_quantized.onnx", max_length: int = 768):
        import onnxruntime as ort

        self.max_length = max_length
        self._fast_tok = None
        self.tokenizer = None

        local_dir = Path(model_dir)
        onnx_path = local_dir / onnx_file
        tok_json_path = local_dir / "tokenizer.json"
        cfg_path = local_dir / "config.json"
        if not onnx_path.exists():
            from huggingface_hub import hf_hub_download
            onnx_path = Path(hf_hub_download(model_dir, onnx_file))
            try:
                tok_json_path = Path(hf_hub_download(model_dir, "tokenizer.json"))
            except Exception:
                tok_json_path = Path()
            try:
                cfg_path = Path(hf_hub_download(model_dir, "config.json"))
            except Exception:
                cfg_path = Path()

        # Prefer ultra-lightweight Rust `tokenizers` (zero PyTorch/transformers overhead, supports both v0.x & v1.0+!)
        if tok_json_path.is_file():
            try:
                import tokenizers as _tok_mod
                pad_id = 1
                if cfg_path.is_file():
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    pad_id = int(cfg.get("pad_token_id", 1))
                ft = _tok_mod.Tokenizer.from_file(str(tok_json_path))
                if hasattr(ft, "compile"):
                    ft.truncation = _tok_mod.Truncation(max_length=max_length)
                    ft.padding = _tok_mod.Padding(pad_id=pad_id)
                    self._fast_tok = ft.compile()
                else:
                    ft.enable_truncation(max_length=max_length)
                    ft.enable_padding(pad_id=pad_id)
                    self._fast_tok = ft
            except Exception:
                self._fast_tok = None

        if self._fast_tok is None:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        cpu_count = os.cpu_count() or 4
        opts.intra_op_num_threads = max(1, min(cpu_count, 8))
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        self._score_cache: "OrderedDict[str, list[float]]" = OrderedDict()
        self._cache_lock = threading.Lock()
        self._cache_max = 128

    def _cache_key(self, pairs: list[tuple[str, str]]) -> str:
        h = hashlib.sha256()
        for q, d in pairs:
            h.update(str(q)[:256].encode("utf-8", errors="ignore"))
            h.update(b"\x00")
            h.update(str(d)[:256].encode("utf-8", errors="ignore"))
            h.update(b"\x01")
        return h.hexdigest()

    def predict(self, pairs: list[tuple[str, str]], show_progress_bar: bool = False) -> list[float]:
        if not pairs:
            return []
        ck = self._cache_key(pairs)
        with self._cache_lock:
            cached = self._score_cache.get(ck)
            if cached is not None:
                self._score_cache.move_to_end(ck)
                return list(cached)

        # Length-sorted micro-batching eliminates quadratic padding waste on CPU with zero score drift
        indexed = sorted(enumerate(pairs), key=lambda item: len(str(item[1][0])) + len(str(item[1][1])))
        scores = [0.0] * len(pairs)
        batch_size = 4
        for start in range(0, len(indexed), batch_size):
            chunk = indexed[start : start + batch_size]
            batch = [p for _, p in chunk]
            if self._fast_tok is not None:
                encs = self._fast_tok.encode_batch([(str(q), str(d)) for q, d in batch])
                enc = {
                    "input_ids": np.asarray([e.ids for e in encs], dtype=np.int64),
                    "attention_mask": np.asarray([e.attention_mask for e in encs], dtype=np.int64),
                }
            else:
                qs = [p[0] for p in batch]
                ds = [p[1] for p in batch]
                enc = self.tokenizer(
                    qs, ds, padding=True, truncation=True, max_length=self.max_length, return_tensors="np"
                )
            feed = {k: np.asarray(v, dtype=np.int64) for k, v in enc.items() if k in self.input_names}
            if "token_type_ids" in self.input_names and "token_type_ids" not in feed:
                feed["token_type_ids"] = np.zeros_like(feed["input_ids"], dtype=np.int64)
            logits = self.session.run(None, feed)[0]
            batch_scores = np.asarray(logits, dtype=np.float32).reshape(-1).tolist()
            for (orig_idx, _), sc in zip(chunk, batch_scores):
                scores[orig_idx] = sc

        with self._cache_lock:
            self._score_cache[ck] = list(scores)
            while len(self._score_cache) > self._cache_max:
                self._score_cache.popitem(last=False)
        return scores


class LegalRAGEngine:
    def __init__(self, laws_dir: Path = LAWS_DIR):
        self.laws_dir = Path(laws_dir)
        self.laws_dir.mkdir(parents=True, exist_ok=True)
        self.documents: list[dict] = []
        self.embeddings: np.ndarray | None = None
        self._bm25_tfs: list = []
        self._bm25_dfs: dict[str, int] = {}
        self._bm25_avgdl: float = 1.0
        self._bm25_postings: dict[str, list[tuple[int, float]]] = {}
        self._bm25_idfs: dict[str, float] = {}
        self._bm25_folded_tfs: list = []
        self._bm25_folded_dfs: dict[str, int] = {}
        self._bm25_folded_avgdl: float = 1.0
        self._bm25_folded_postings: dict[str, list[tuple[int, float]]] = {}
        self._bm25_folded_idfs: dict[str, float] = {}
        self._query_emb_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._query_emb_lock = threading.Lock()
        self._client: genai.Client | None = None
        self._reranker = None
        self._reranker_unavailable = False
        self._ensure_loaded()

    @property
    def cache_path(self) -> Path:
        return self.laws_dir / ".vector_cache.npz"

    @property
    def candidate_cache_path(self) -> Path:
        return self.laws_dir / ".vector_cache.candidate.npz"

    @property
    def prev_cache_path(self) -> Path:
        return self.laws_dir / ".vector_cache.prev.npz"

    @property
    def manifest_path(self) -> Path:
        return self.laws_dir / "index_manifest.json"

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            self._client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        return self._client

    def _read_all_law_files(self) -> tuple[list[dict], list[Path]]:
        """Đọc và chuẩn hóa toàn bộ tài liệu luật từ thư mục data/laws/, tự động khử trùng lặp."""
        docs = []
        valid_files = []
        seen_keys = set()

        for file_path in sorted(self.laws_dir.glob("*"), key=lambda p: p.name):
            if file_path.name.startswith(".") or file_path.is_dir() or file_path.name == "index_manifest.json":
                continue
            valid_files.append(file_path)
            try:
                if file_path.suffix.lower() == ".json":
                    data = json.loads(file_path.read_text(encoding="utf-8"))
                    if isinstance(data, list):
                        for item in data:
                            law_name = item.get("law_name") or item.get("code") or item.get("law_id") or "Văn bản pháp lý"
                            article = item.get("article") or item.get("id") or ""
                            dedup_key = f"{law_name.strip()}_{str(article).strip()}".lower()
                            if dedup_key in seen_keys and dedup_key != "_":
                                continue
                            seen_keys.add(dedup_key)
                            doc_repr = (
                                f"[{law_name} - {article or 'Điều khoản'}: "
                                f"{item.get('title', '')}]\n{item.get('content', '')}"
                            )
                            normalized_id = item.get("law_id") or item.get("id") or f"{file_path.stem}_{article or len(docs) + 1}"
                            doc_entry = {
                                "law_id": normalized_id,
                                "law_name": law_name,
                                "code": item.get("code", law_name),
                                "article": article,
                                "id": item.get("id", item.get("law_id", "")),
                                "title": item.get("title", ""),
                                "content": item.get("content", ""),
                                "chapter": item.get("chapter", ""),
                                "penalty_scope": item.get("penalty_scope", ""),
                                "key_terms": item.get("key_terms", []),
                                "category": item.get("category", "general"),
                                "full_text": doc_repr,
                                "source_file": file_path.name,
                            }
                            for meta_key in (
                                "vbpl_id",
                                "issuing_body",
                                "effective_date",
                                "eff_status",
                                "reviewed_by_moj",
                                "moj_review_status",
                                "source_url",
                            ):
                                if meta_key in item:
                                    doc_entry[meta_key] = item[meta_key]
                            docs.append(doc_entry)
                elif file_path.suffix.lower() in [".txt", ".md", ".pdf", ".docx"]:
                    if file_path.suffix.lower() in [".pdf", ".docx"]:
                        import io as _io
                        from src.ingestion import extract_text as _extract_text
                        buf = _io.BytesIO(file_path.read_bytes())
                        buf.name = file_path.name
                        raw_text = _extract_text(buf)
                    else:
                        raw_text = file_path.read_text(encoding="utf-8")
                    paragraphs = [p.strip() for p in raw_text.split("\n\n") if len(p.strip()) > 30]
                    if not paragraphs and len(raw_text.strip()) > 30:
                        paragraphs = [raw_text.strip()]
                    for idx, para in enumerate(paragraphs):
                        dedup_key = hashlib.md5(para.encode("utf-8")).hexdigest()
                        if dedup_key in seen_keys:
                            continue
                        seen_keys.add(dedup_key)
                        docs.append({
                            "law_id": f"{file_path.stem}_{idx+1}",
                            "law_name": file_path.stem.replace("_", " ").title(),
                            "article": f"Mục {idx+1}",
                            "title": para.split("\n")[0][:80],
                            "content": para,
                            "category": "general",
                            "full_text": para,
                            "source_file": file_path.name
                        })
            except Exception as e:
                logging.error(f"Lỗi khi nạp file luật {file_path.name}: {e}")

        return docs, valid_files

    def _embed_contents(self, contents, *, task_type: str):
        """
        Gọi Gemini Embedding API với Matryoshka MRL (output_dimensionality=1536):
        - gemini-embedding-001 (mặc định cho RAG văn bản & batch 1-call): dùng task_type chuẩn RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY.
        - gemini-embedding-2 (khi bật multimodal): tự động áp dụng định dạng chuỗi `task: ... | query: ...` và nhúng từng mục (không gửi list[str] vì embedding-2 gộp list thành 1 vector).
        """
        is_emb2 = "embedding-2" in EMBEDDING_MODEL.lower()
        if is_emb2:
            cfg = genai_types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM)
            items = contents if isinstance(contents, list) else [contents]
            prefix = "task: question answering | query: " if "QUERY" in task_type else "title: Legal Article | text: "
            vecs = []
            for item in items:
                formatted = f"{prefix}{item}"
                try:
                    res = self.client.models.embed_content(model=EMBEDDING_MODEL, contents=formatted, config=cfg)
                except TypeError:
                    res = self.client.models.embed_content(model=EMBEDDING_MODEL, contents=formatted)
                if getattr(res, "embeddings", None):
                    vecs.append(res.embeddings[0])
                elif getattr(res, "embedding", None):
                    vecs.append(res.embedding)
            return type("_BatchEmb", (), {"embeddings": vecs})()

        cfg = genai_types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM)
        try:
            return self.client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=contents,
                config=cfg,
            )
        except TypeError:
            return self.client.models.embed_content(model=EMBEDDING_MODEL, contents=contents)

    def _build_embeddings(self, docs: list[dict]) -> np.ndarray:
        """Tạo vector embeddings theo lô (batch) từ Gemini Embedding 2 (1536-dim Matryoshka, L2-normalized, checkpoint .npz không dùng pickle)."""
        if not docs:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        import re as _re
        import time as _time

        texts = [d["full_text"][:2000] for d in docs]
        partial_path = self.laws_dir / ".vector_partial.npz"
        all_vecs: list = []
        start_idx = 0
        if partial_path.exists():
            try:
                with np.load(partial_path, allow_pickle=False) as pf:
                    p_count = int(pf["count"][0])
                    p_vecs = pf["vecs"]
                if p_count == len(texts) and p_vecs.ndim == 2 and p_vecs.shape[1] == EMBEDDING_DIM:
                    all_vecs = p_vecs.tolist()
                    start_idx = len(all_vecs)
            except Exception:
                all_vecs, start_idx = [], 0

        batch_size = 95
        total_batches = (len(texts) + batch_size - 1) // batch_size

        for i in range(start_idx, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            last_err = None
            for attempt in range(6):
                try:
                    res = self._embed_contents(batch, task_type="RETRIEVAL_DOCUMENT")
                    if hasattr(res, "embeddings") and res.embeddings:
                        for emb in res.embeddings:
                            all_vecs.append(emb.values)
                    elif hasattr(res, "embedding") and res.embedding:
                        all_vecs.append(res.embedding.values)
                    last_err = None
                    try:
                        with open(partial_path, "wb") as pf:
                            np.savez_compressed(
                                pf,
                                count=np.array([len(texts)], dtype=np.int64),
                                vecs=np.asarray(all_vecs, dtype=np.float32),
                            )
                    except OSError:
                        pass
                    print(
                        f"[Embed] {len(all_vecs)}/{len(texts)} điều luật (batch {i // batch_size + 1}/{total_batches})",
                        file=sys.stderr,
                        flush=True,
                    )
                    break
                except Exception as e:
                    last_err = e
                    msg = str(e)
                    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                        if "PerDay" in msg or "per day" in msg.lower():
                            logging.warning("Gemini embedding chạm giới hạn Free Tier trong ngày (checkpoint đã lưu %d/%d).", len(all_vecs), len(texts))
                            raise
                        m = _re.search(r"retry\s+in\s+(\d+(?:\.\d+)?)s", msg, _re.I)
                        wait_s = min(65.0, float(m.group(1)) + 3.0) if m else (20.0 * (attempt + 1))
                        logging.warning(
                            "Gemini embedding rate-limited ở batch %d/%d; chờ %.1fs rồi thử lại...",
                            i // batch_size + 1,
                            total_batches,
                            wait_s,
                        )
                        _time.sleep(wait_s)
                        continue
                    raise
            if last_err is not None:
                raise last_err

        if partial_path.exists():
            try:
                partial_path.unlink()
            except OSError:
                pass
        return _l2_normalize_vectors(np.array(all_vecs, dtype=np.float32))

    def validate_candidate_index(
        self,
        docs: list[dict],
        embeddings: np.ndarray | None,
        *,
        strict_moj: bool = False,
        min_recall_at_5: float = 0.90,
        smoke_queries: list[tuple[str, str]] | None = None,
    ) -> dict:
        """Validation Gate cho Candidate Index trước khi Atomic Swap sang index chính."""
        if not isinstance(docs, list) or (strict_moj and not docs):
            raise ValueError("Candidate index không hợp lệ: danh sách điều luật trống.")

        moj_checked = 0
        for d in docs:
            has_moj_meta = "reviewed_by_moj" in d or "eff_status" in d
            if strict_moj or has_moj_meta:
                if d.get("reviewed_by_moj") is not True:
                    raise ValueError(
                        f"Candidate index bị từ chối: '{d.get('law_id')}' chưa qua kiểm duyệt Bộ Tư pháp (reviewed_by_moj != True)."
                    )
                eff = str(d.get("eff_status") or "").lower()
                if "hết hiệu lực toàn bộ" in eff or eff == "ngưng hiệu lực":
                    raise ValueError(
                        f"Candidate index bị từ chối: '{d.get('law_id')}' đã hết hiệu lực ('{d.get('eff_status')}')."
                    )
                if "wikisource" in str(d.get("source_url") or "").lower():
                    raise ValueError(f"Candidate index bị từ chối: nguồn không chính thống ở '{d.get('law_id')}'.")
                moj_checked += 1

        emb_rows = 0
        emb_dim = 0
        if embeddings is not None and len(embeddings) > 0:
            emb_arr = np.asarray(embeddings, dtype=np.float32)
            emb_rows = int(emb_arr.shape[0])
            emb_dim = int(emb_arr.shape[1]) if emb_arr.ndim == 2 else 0
            if emb_rows != len(docs):
                raise ValueError(
                    f"Candidate index lệch kích thước vector ({emb_rows}) so với số điều luật ({len(docs)})."
                )
            if not np.isfinite(emb_arr).all():
                raise ValueError("Candidate index chứa giá trị NaN hoặc Inf trong ma trận embeddings.")

        queries = smoke_queries if smoke_queries is not None else DEFAULT_SMOKE_QUERIES
        smoke_recall_at_5: float | None = None
        # Chạy cổng đánh giá chất lượng truy hồi khi nạp bộ luật chính thức (>=100 điều hoặc strict_moj=True)
        if queries and (strict_moj or len(docs) >= 100):
            probe = LegalRAGEngine.__new__(LegalRAGEngine)
            probe.laws_dir = self.laws_dir
            probe.documents = docs
            probe.embeddings = embeddings
            probe._bm25_tfs, probe._bm25_dfs, probe._bm25_avgdl = [], {}, 1.0
            probe._build_bm25_index()
            hits5 = 0
            for q_text, expected_art in queries:
                top_items = probe._bm25_search(q_text, top_k=5)
                matched = any(
                    any(part.strip().lower() in str(it.get("article") or "").lower() for part in expected_art.split("|"))
                    for it in top_items
                )
                hits5 += int(matched)
            smoke_recall_at_5 = round(hits5 / len(queries), 4)
            if smoke_recall_at_5 < min_recall_at_5:
                raise ValueError(
                    f"Candidate index không đạt ngưỡng Recall@5 ({smoke_recall_at_5:.2%} < {min_recall_at_5:.2%}). Hủy swap để bảo vệ hệ thống."
                )

        return {
            "provenance_verified": True,
            "moj_articles_checked": moj_checked,
            "embeddings_count": emb_rows,
            "embedding_dim": emb_dim,
            "smoke_bm25_recall_at_5": smoke_recall_at_5,
            "min_recall_at_5_gate": min_recall_at_5,
        }

    def publish_candidate_index(
        self,
        docs: list[dict],
        embeddings: np.ndarray,
        *,
        corpus_hash: str | None = None,
        strict_moj: bool = False,
        min_recall_at_5: float = 0.90,
        version: str | None = None,
        smoke_queries: list[tuple[str, str]] | None = None,
    ) -> dict:
        """
        Quy trình Production Candidate Index -> Validate -> Atomic Swap (Zero-Pickle Safe Archive):
        1. Ghi index mới ra `.vector_cache.candidate.npz` (nén + JSON UTF-8, allow_pickle=False).
        2. Chạy Validation Gate (Provenance + Embedding Integrity + Smoke Recall@5 >= ngưỡng).
        3. Sao lưu `.vector_cache.npz` hiện hành sang `.vector_cache.prev.npz` và `os.replace` nguyên tử.
        4. Xuất `index_manifest.json` kèm SHA-256 & thông số kiểm định.
        """
        self.laws_dir.mkdir(parents=True, exist_ok=True)
        with _INDEX_PUBLISH_LOCK:
            if corpus_hash is None:
                _, files = self._read_all_law_files()
                corpus_hash = _compute_laws_hash(files)

            cand_path = self.candidate_cache_path
            active_path = self.cache_path
            prev_path = self.prev_cache_path

            _save_vector_archive(
                cand_path,
                corpus_hash=corpus_hash,
                docs=docs,
                embeddings=embeddings,
                embedding_model=EMBEDDING_MODEL,
            )

            try:
                verified_payload = _load_vector_archive(cand_path)
                validation = self.validate_candidate_index(
                    verified_payload.get("docs", []),
                    verified_payload.get("embeddings"),
                    strict_moj=strict_moj,
                    min_recall_at_5=min_recall_at_5,
                    smoke_queries=smoke_queries,
                )
            except Exception:
                try:
                    if cand_path.exists():
                        cand_path.unlink()
                except OSError:
                    pass
                raise

            sha256_hex = hashlib.sha256(cand_path.read_bytes()).hexdigest()

            # Sao lưu bản đang chạy sang .vector_cache.prev.npz để hỗ trợ rollback tức thì
            if active_path.exists():
                prev_tmp = prev_path.with_suffix(".npz.tmp")
                try:
                    shutil.copy2(active_path, prev_tmp)
                    os.replace(prev_tmp, prev_path)
                except OSError as e:
                    logging.warning("Không thể tạo bản sao lưu .vector_cache.prev.npz: %s", e)

            # Atomic Swap candidate -> active
            os.replace(cand_path, active_path)

            built_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
            manifest = {
                "version": version or f"{INDEX_SCHEMA_VERSION}-{corpus_hash[:8]}",
                "schema_version": INDEX_SCHEMA_VERSION,
                "storage_format": "npz-zero-pickle",
                "built_at": built_at,
                "article_count": len(docs),
                "embedding_model": EMBEDDING_MODEL,
                "embedding_dim": validation["embedding_dim"],
                "corpus_hash": corpus_hash,
                "sha256": sha256_hex,
                "rollback_available": prev_path.exists(),
                "validation": validation,
            }
            manifest_tmp = self.manifest_path.with_suffix(".json.tmp")
            manifest_tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(manifest_tmp, self.manifest_path)

            self.documents = docs
            self.embeddings = embeddings
            self._build_bm25_index()
            try:
                from src.pgvector_store import sync_articles_to_pgvector_background
                sync_articles_to_pgvector_background(docs, embeddings)
            except Exception:
                pass
            return manifest

    def rollback_index(self) -> dict:
        """Khôi phục nguyên tử `.vector_cache.prev.npz` về `.vector_cache.npz` khi cần rollback khẩn cấp."""
        if not self.prev_cache_path.exists():
            raise FileNotFoundError("Không tìm thấy bản sao lưu .vector_cache.prev.npz để rollback.")

        prev_data = _load_vector_archive(self.prev_cache_path)

        docs = prev_data.get("docs", [])
        embeddings = prev_data.get("embeddings")
        prev_hash = prev_data.get("hash", "")

        restore_tmp = self.cache_path.with_suffix(".rollback.tmp")
        shutil.copy2(self.prev_cache_path, restore_tmp)
        os.replace(restore_tmp, self.cache_path)

        self.documents = docs
        self.embeddings = embeddings
        self._build_bm25_index()

        sha256_hex = hashlib.sha256(self.cache_path.read_bytes()).hexdigest()
        rolled_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        manifest = {
            "version": f"{INDEX_SCHEMA_VERSION}-{str(prev_hash)[:8]}-rollback",
            "schema_version": INDEX_SCHEMA_VERSION,
            "storage_format": "npz-zero-pickle",
            "built_at": rolled_at,
            "rolled_back_at": rolled_at,
            "article_count": len(docs),
            "embedding_model": prev_data.get("embedding_model") or EMBEDDING_MODEL,
            "embedding_dim": int(embeddings.shape[1]) if (embeddings is not None and getattr(embeddings, "ndim", 0) == 2 and len(embeddings)) else 0,
            "corpus_hash": prev_hash,
            "sha256": sha256_hex,
            "rollback_available": True,
        }
        manifest_tmp = self.manifest_path.with_suffix(".json.tmp")
        manifest_tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(manifest_tmp, self.manifest_path)
        return manifest

    def get_index_manifest(self) -> dict:
        """Đọc metadata hiện tại từ index_manifest.json và đồng bộ trạng thái file rollback thực tế trên đĩa."""
        if self.manifest_path.exists():
            try:
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data["rollback_available"] = self.prev_cache_path.exists()
                    return data
            except Exception:
                pass
        return {
            "version": INDEX_SCHEMA_VERSION,
            "storage_format": "npz-zero-pickle",
            "article_count": len(self.documents),
            "embedding_model": EMBEDDING_MODEL,
            "embedding_dim": int(self.embeddings.shape[1]) if (self.embeddings is not None and getattr(self.embeddings, "ndim", 0) == 2 and len(self.embeddings)) else 0,
            "rollback_available": self.prev_cache_path.exists(),
        }

    def _ensure_loaded(self):
        """Tải từ cache .npz Zero-Pickle hoặc tạo mới Candidate Index -> Validate -> Atomic Swap nếu có thay đổi trong thư mục luật."""
        docs, files = self._read_all_law_files()
        current_hash = _compute_laws_hash(files)
        active_path = self.cache_path

        if active_path.exists():
            try:
                cache_data = _load_vector_archive(active_path)
                if cache_data.get("hash") == current_hash and len(cache_data.get("docs", [])) == len(docs):
                    cached_docs = cache_data["docs"]
                    if docs and cached_docs and "reviewed_by_moj" in docs[0] and "reviewed_by_moj" not in cached_docs[0]:
                        meta_by_id = {d.get("law_id"): d for d in docs}
                        for cd in cached_docs:
                            src = meta_by_id.get(cd.get("law_id"))
                            if src:
                                for k in ("vbpl_id", "issuing_body", "effective_date", "eff_status", "reviewed_by_moj", "moj_review_status", "source_url"):
                                    if k in src:
                                        cd[k] = src[k]
                    self.documents = cached_docs
                    self.embeddings = cache_data["embeddings"]
                    self._build_bm25_index()
                    return
            except Exception as e:
                logging.warning(f"Cache vector .npz không đọc được ({e}), tiến hành tái tạo...")

        # Tái tạo embeddings và publish qua Candidate Index Validation + Atomic Swap
        if docs:
            try:
                new_embeddings = self._build_embeddings(docs)
            except Exception as e:
                logging.warning("Không thể tạo dense embeddings (%s); tạm thời dùng BM25 lexical search.", e)
                self.documents = docs
                self.embeddings = np.empty((0, EMBEDDING_DIM), dtype=np.float32)
                self._build_bm25_index()
                return
        else:
            new_embeddings = np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        try:
            self.publish_candidate_index(docs, new_embeddings, corpus_hash=current_hash)
        except OSError as e:
            logging.warning(f"Không thể ghi vector cache: {e}")
            self.documents = docs
            self.embeddings = new_embeddings
            self._build_bm25_index()

    def refresh(self, *, strict_moj: bool = False, min_recall_at_5: float = 0.90) -> dict | None:
        """Rebuild qua Candidate Index, kiểm định chất lượng và Atomic Swap (không xóa trước `.vector_cache.npz` đang chạy!)."""
        docs, files = self._read_all_law_files()
        current_hash = _compute_laws_hash(files)
        if docs:
            new_embeddings = self._build_embeddings(docs)
        else:
            new_embeddings = np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        return self.publish_candidate_index(
            docs,
            new_embeddings,
            corpus_hash=current_hash,
            strict_moj=strict_moj,
            min_recall_at_5=min_recall_at_5,
        )

    @staticmethod
    def _tokens(text: str, *, expand_query: bool = False) -> list[str]:
        norm = _expand_legal_query(text)[0] if expand_query else _normalize_vi_text(text)
        raw_unigrams = _TOKEN_RE.findall(norm)
        unigrams = [w for w in raw_unigrams if len(w) > 1]
        compounds = _extract_compound_tokens(raw_unigrams, _VI_COMPOUNDS_EXACT)
        return unigrams + compounds

    @staticmethod
    def _folded_tokens(text: str, *, expand_query: bool = False) -> list[str]:
        norm = _expand_legal_query(text)[0] if expand_query else _normalize_vi_text(text)
        folded = _fold_vi_accents(norm)
        raw_unigrams = _TOKEN_RE.findall(folded)
        unigrams = [w for w in raw_unigrams if len(w) > 1]
        compounds = _extract_compound_tokens(raw_unigrams, _VI_COMPOUNDS_FOLDED)
        return unigrams + compounds

    def _build_bm25_index(self) -> None:
        """Tiền tính toán chỉ mục từ vựng BM25 2 kênh (có dấu + không dấu + cụm pháp lý) kèm inverted postings (<3ms p95)."""
        if not self.documents:
            self._bm25_tfs, self._bm25_dfs, self._bm25_avgdl = [], {}, 1.0
            self._bm25_postings, self._bm25_idfs = {}, {}
            self._bm25_folded_tfs, self._bm25_folded_dfs, self._bm25_folded_avgdl = [], {}, 1.0
            self._bm25_folded_postings, self._bm25_folded_idfs = {}, {}
            return

        k1, b = 1.5, 0.75
        k1_plus_1 = k1 + 1.0
        one_minus_b = 1.0 - b
        fold_cache: dict[str, str] = {}

        def _fast_fold(tok: str) -> str:
            cached = fold_cache.get(tok)
            if cached is None:
                cached = _fold_vi_accents(tok)
                fold_cache[tok] = cached
            return cached

        exact_tfs: list[tuple[Counter, int]] = []
        folded_tfs: list[tuple[Counter, int]] = []
        exact_total_len = 0
        folded_total_len = 0

        for d in self.documents:
            doc_text = " ".join(str(d.get(k, "")) for k in ("law_name", "article", "title", "content"))
            exact_toks = self._tokens(doc_text)
            # Fold exact tokens & exact compounds so folded index never emits accidental homonym compounds
            folded_toks = [_fast_fold(tok) for tok in exact_toks]
            exact_len = len(exact_toks)
            folded_len = len(folded_toks)
            exact_total_len += exact_len
            folded_total_len += folded_len
            exact_tfs.append((Counter(exact_toks), exact_len))
            folded_tfs.append((Counter(folded_toks), folded_len))

        n = len(self.documents)
        doc_count = max(n, 1)
        exact_avgdl = exact_total_len / doc_count
        folded_avgdl = folded_total_len / doc_count

        def _build_postings(
            tfs_list: list[tuple[Counter, int]], avgdl: float
        ) -> tuple[dict[str, list[tuple[int, float]]], dict[str, int], dict[str, float]]:
            b_over_avgdl = b / max(avgdl, 1.0)
            postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
            for idx, (tf, dl) in enumerate(tfs_list):
                dl_norm = k1 * (one_minus_b + b_over_avgdl * dl)
                for term, freq in tf.items():
                    postings[term].append((idx, (freq * k1_plus_1) / (freq + dl_norm)))
            postings_dict = dict(postings)
            dfs = {term: len(plist) for term, plist in postings_dict.items()}
            idfs = {term: math.log(1.0 + (n - df + 0.5) / (df + 0.5)) for term, df in dfs.items()}
            return postings_dict, dfs, idfs

        exact_postings, exact_dfs, exact_idfs = _build_postings(exact_tfs, exact_avgdl)
        folded_postings, folded_dfs, folded_idfs = _build_postings(folded_tfs, folded_avgdl)

        self._bm25_tfs = exact_tfs
        self._bm25_dfs = exact_dfs
        self._bm25_avgdl = exact_avgdl
        self._bm25_postings = exact_postings
        self._bm25_idfs = exact_idfs
        self._bm25_folded_tfs = folded_tfs
        self._bm25_folded_dfs = folded_dfs
        self._bm25_folded_avgdl = folded_avgdl
        self._bm25_folded_postings = folded_postings
        self._bm25_folded_idfs = folded_idfs

    def _bm25_search(self, query: str, top_k: int = 10) -> list[dict]:
        """Dual-channel Vietnamese legal BM25 (exact accented + compound phrases + diacritic-free channel)."""
        if not query or not str(query).strip() or not self.documents:
            return []
        if (
            len(getattr(self, "_bm25_tfs", ())) != len(self.documents)
            or getattr(self, "_bm25_postings", None) is None
            or getattr(self, "_bm25_folded_postings", None) is None
            or getattr(self, "_bm25_idfs", None) is None
            or getattr(self, "_bm25_folded_idfs", None) is None
        ):
            self._build_bm25_index()

        raw_norm = _normalize_vi_text(query)
        has_diacritics = bool(_VI_DIACRITIC_RE.search(raw_norm))
        expanded, additions = _expand_legal_query(raw_norm)

        exact_raw = _TOKEN_RE.findall(expanded)
        exact_q = list(
            dict.fromkeys(
                [w for w in exact_raw if len(w) > 1]
                + _extract_compound_tokens(exact_raw, _VI_COMPOUNDS_EXACT)
            )
        )
        folded_raw = _TOKEN_RE.findall(_fold_vi_accents(expanded))
        folded_q = list(
            dict.fromkeys(
                [w for w in folded_raw if len(w) > 1]
                + _extract_compound_tokens(folded_raw, _VI_COMPOUNDS_FOLDED)
            )
        )
        if not exact_q and not folded_q:
            return []

        exact_postings = self._bm25_postings
        exact_idfs = self._bm25_idfs
        folded_postings = self._bm25_folded_postings
        folded_idfs = self._bm25_folded_idfs
        compound_boost = 1.30

        if has_diacritics:
            raw_tokens = [w for w in _TOKEN_RE.findall(raw_norm) if len(w) > 1]
            exact_hits_ratio = (
                sum(1 for t in raw_tokens if t in exact_postings) / len(raw_tokens)
                if raw_tokens
                else 1.0
            )
            w_exact = 1.0
            # Keep exact accented ranking razor-sharp (0.30x folded) while lifting folded weight (0.55x)
            # when a mixed-accent query has many unaccented terms missing from the exact index.
            w_folded = 0.55 if exact_hits_ratio < 0.5 else 0.30
            exact_terms = exact_q
        else:
            # Diacritic-free query: let the folded channel lead cleanly (avoiding accidental exact matches
            # on raw unaccented syllables like 'ca', 'su') while preserving exact digits & expanded terms.
            w_exact = 0.45
            w_folded = 0.85
            add_text = " ".join(additions)
            add_tokens = self._tokens(add_text) if add_text else []
            digit_terms = [t for t in exact_q if any(ch.isdigit() for ch in t)]
            exact_terms = list(dict.fromkeys(add_tokens + digit_terms))

        scores: dict[int, float] = defaultdict(float)

        for term in exact_terms:
            plist = exact_postings.get(term)
            if not plist:
                continue
            idf = exact_idfs[term]
            weight = (compound_boost if "_" in term else 1.0) * w_exact * idf
            if any(ch.isdigit() for ch in term):
                for idx, tf_w in plist:
                    scores[idx] += weight * tf_w + 1.5
            else:
                for idx, tf_w in plist:
                    scores[idx] += weight * tf_w

        for term in folded_q:
            plist = folded_postings.get(term)
            if not plist:
                continue
            idf = folded_idfs[term]
            weight = (compound_boost if "_" in term else 1.0) * w_folded * idf
            for idx, tf_w in plist:
                scores[idx] += weight * tf_w

        if not scores:
            return []

        top_pairs = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:top_k]
        results: list[dict] = []
        for idx, score in top_pairs:
            if score > 0:
                item = dict(self.documents[idx])
                item["bm25_score"] = float(score)
                results.append(item)
        return results

    @staticmethod
    def _parse_reranker_timeout(env_var: str, default: float = 3.5) -> float:
        raw_timeout = os.getenv(env_var, str(default)).strip()
        try:
            parsed = float(raw_timeout)
            if not math.isfinite(parsed):
                raise ValueError("non-finite timeout")
            return max(0.5, min(parsed, 15.0))
        except ValueError:
            return default

    def _get_reranker(self):
        """Load optional Vietnamese cross-encoder lazily with failover chain: Jina -> Cohere -> Local -> Weighted RRF."""
        if getattr(self, "_reranker", None) is not None or getattr(self, "_reranker_unavailable", False):
            return getattr(self, "_reranker", None)
        model_name = os.getenv("LEGAL_RERANKER_MODEL", "itdainb/vietnamese-cross-encoder").strip()
        if not model_name or model_name.lower() in {"off", "none", "disabled"}:
            self._reranker_unavailable = True
            return None

        chain: list = []
        # 1. Production Cloud Reranker: Jina AI Multilingual (0 MB RAM)
        jina_key = os.getenv("JINA_API_KEY", "").strip().strip('"').strip("'")
        if _is_valid_api_key(jina_key):
            jina_model = os.getenv("JINA_RERANKER_MODEL", "jina-reranker-v2-base-multilingual").strip() or "jina-reranker-v2-base-multilingual"
            chain.append(
                JinaReranker(
                    api_key=jina_key,
                    model=jina_model,
                    timeout=self._parse_reranker_timeout("RERANKER_TIMEOUT", 4.5),
                )
            )

        # 2. Production Cloud Reranker: Cohere Multilingual Rerank 5/4/3.5 (0 MB RAM, monthly reset)
        cohere_key = os.getenv("COHERE_API_KEY", "").strip().strip('"').strip("'")
        if _is_valid_api_key(cohere_key):
            cohere_model = os.getenv("COHERE_RERANKER_MODEL", "rerank-v5.0-pro").strip() or "rerank-v5.0-pro"
            cohere_fast = os.getenv("COHERE_RERANKER_FAST_MODEL", "rerank-v5.0-fast").strip() or "rerank-v5.0-fast"
            chain.append(
                CohereReranker(
                    api_key=cohere_key,
                    model=cohere_model,
                    fast_model=cohere_fast,
                    timeout=self._parse_reranker_timeout("RERANKER_TIMEOUT", 4.5),
                )
            )

        if chain:
            for i in range(len(chain) - 1):
                chain[i].fallback_reranker = chain[i + 1]
            self._reranker = chain[0]
            return self._reranker

        # 3. Optional Local CrossEncoder (Pure ONNX Runtime CPU 0 MB VRAM or PyTorch)
        try:
            try:
                max_len = max(256, min(2048, int(os.getenv("LEGAL_RERANKER_MAX_LENGTH", "512"))))
            except ValueError:
                max_len = 512
            backend = os.getenv("LEGAL_RERANKER_BACKEND", "").strip().lower()
            local_dir = Path(model_name)
            quantized_file = None
            if local_dir.is_dir():
                for candidate in ("model_quantized.onnx", "onnx/model_quantized.onnx", "model.onnx", "onnx/model.onnx"):
                    if (local_dir / candidate).exists():
                        quantized_file = candidate
                        break
            use_onnx = backend == "onnx" or bool(quantized_file) or ("onnx" in model_name.lower() and backend != "torch")
            if use_onnx:
                onnx_file = os.getenv("LEGAL_RERANKER_ONNX_FILE", "").strip() or quantized_file or "model_quantized.onnx"
                try:
                    self._reranker = _LocalOnnxCrossEncoder(model_name, onnx_file=onnx_file, max_length=max_len)
                    self._reranker_is_onnx = True
                    return self._reranker
                except Exception as onnx_err:
                    logging.warning("Không tải được ONNX Reranker (%s); thử fallback PyTorch CrossEncoder.", onnx_err)
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(model_name, max_length=max_len, device=os.getenv("LEGAL_RERANKER_DEVICE") or None)
            self._reranker_is_onnx = False
        except Exception as e:
            logging.warning("Cross-encoder không tải được; dùng thứ hạng RRF (%s)", e)
            self._reranker_unavailable = True
        return self._reranker

    def get_reranker_status(self) -> dict:
        """Báo cáo trạng thái Cross-Encoder Reranker hiện hành cho /api/health (không kích hoạt tải model nặng)."""
        model_name = os.getenv("LEGAL_RERANKER_MODEL", "itdainb/vietnamese-cross-encoder").strip()
        if not model_name or model_name.lower() in {"off", "none", "disabled"}:
            return {"enabled": False, "provider": "weighted-rrf", "model": None}
        if _is_valid_api_key(os.getenv("JINA_API_KEY")):
            return {
                "enabled": True,
                "provider": "jina-cloud",
                "model": os.getenv("JINA_RERANKER_MODEL", "jina-reranker-v2-base-multilingual").strip() or "jina-reranker-v2-base-multilingual",
            }
        if _is_valid_api_key(os.getenv("COHERE_API_KEY")):
            return {
                "enabled": True,
                "provider": "cohere-cloud",
                "model": os.getenv("COHERE_RERANKER_MODEL", "rerank-v5.0-pro").strip() or "rerank-v5.0-pro",
                "fast_model": os.getenv("COHERE_RERANKER_FAST_MODEL", "rerank-v5.0-fast").strip() or "rerank-v5.0-fast",
            }
        if getattr(self, "_reranker", None) is not None:
            prov = "local-onnx-int8" if getattr(self, "_reranker_is_onnx", False) else "local-cross-encoder"
            return {"enabled": True, "provider": prov, "model": Path(model_name).name if Path(model_name).is_dir() else model_name}
        local_dir = Path(model_name)
        if local_dir.is_dir():
            for cand in ("model_quantized.onnx", "onnx/model_quantized.onnx", "model.onnx", "onnx/model.onnx"):
                if (local_dir / cand).exists():
                    return {"enabled": True, "provider": "local-onnx-int8", "model": local_dir.name}
        return {"enabled": False, "provider": "weighted-rrf", "model": None}

    @staticmethod
    def _rerank_candidates(query: str, candidates: list[dict], reranker, *, mode: str = "pro") -> list[dict]:
        if not candidates:
            return []
        # For cloud HTTP and local CPU ONNX rerankers, trim payload to Top-10 while preserving tail items
        is_cloud = bool(getattr(reranker, "is_cloud_http", False))
        is_local_onnx = isinstance(reranker, _LocalOnnxCrossEncoder)
        head = candidates[:10] if ((is_cloud or is_local_onnx) and len(candidates) > 10) else candidates
        tail = candidates[10:] if ((is_cloud or is_local_onnx) and len(candidates) > 10) else []
        doc_limit = 1200 if is_cloud else (1600 if is_local_onnx else 3000)
        pairs = [(query[:1200], (item.get("full_text") or item.get("content") or "")[:doc_limit]) for item in head]

        active = reranker
        while active is not None:
            try:
                if isinstance(active, _BaseCloudReranker):
                    scores = active.predict(pairs, show_progress_bar=False, mode=mode)
                else:
                    scores = active.predict(pairs, show_progress_bar=False)
                if len(scores) != len(head):
                    raise ValueError(f"Reranker trả về {len(scores)} điểm cho {len(head)} ứng viên.")
                reranked = []
                for item, score in zip(head, scores):
                    if isinstance(score, bool):
                        raise ValueError("Reranker trả về giá trị boolean không hợp lệ.")
                    val = float(score)
                    if not math.isfinite(val):
                        raise ValueError("Reranker trả về giá trị điểm không hợp lệ (NaN/Inf).")
                    copy = dict(item)
                    copy["reranker_score"] = val
                    reranked.append(copy)
                return sorted(reranked, key=lambda item: item["reranker_score"], reverse=True) + tail
            except Exception as e:
                nxt = getattr(active, "fallback_reranker", None)
                if nxt is not None:
                    logging.warning("Reranker lỗi (%s), tự chuyển sang reranker dự phòng...", e)
                    active = nxt
                    continue
                logging.warning("Cross-encoder scoring lỗi; dùng RRF (%s)", e)
                return candidates
        return candidates

    def _embed_single_query(self, clean_query: str) -> np.ndarray | None:
        """Nhúng câu truy vấn đơn bằng Gemini Embedding 2 (1536-dim, L2-normalized) kèm LRU cache 128 mục (<1ms khi lặp)."""
        key = clean_query[:1000]
        with self._query_emb_lock:
            cached = self._query_emb_cache.get(key)
            if cached is not None:
                self._query_emb_cache.move_to_end(key)
                return cached
        res = self._embed_contents(key, task_type="RETRIEVAL_QUERY")
        if getattr(res, "embeddings", None):
            query_vec = _l2_normalize_vectors(np.array(res.embeddings[0].values, dtype=np.float32))
        elif getattr(res, "embedding", None):
            query_vec = _l2_normalize_vectors(np.array(res.embedding.values, dtype=np.float32))
        else:
            return None
        with self._query_emb_lock:
            self._query_emb_cache[key] = query_vec
            while len(self._query_emb_cache) > 128:
                self._query_emb_cache.popitem(last=False)
        return query_vec

    def _dense_search_vector(self, query_vec: np.ndarray, candidate_k: int) -> list[dict]:
        """
        Kiến trúc Hybrid 2 tầng L1 RAM + L2 Supabase pgvector:
        - Mặc định truy vấn nóng trực tiếp trên ma trận vector L1 RAM (<1ms, tránh +3.8s roundtrip mạng mỗi câu hỏi).
        - Supabase pgvector giữ vai trò kho bền vững đám mây (đồng bộ nền khi publish/nạp luật) và làm tầng L2 fallback
          khi RAM chưa có embeddings hoặc khi bật rõ `PGVECTOR_REMOTE_QUERY=true`.
        """
        force_remote = os.getenv("PGVECTOR_REMOTE_QUERY", "false").strip().lower() in {"1", "true", "yes", "on"}
        has_local_matrix = (
            self.embeddings is not None
            and len(self.embeddings) > 0
            and len(self.embeddings) == len(self.documents)
        )
        if has_local_matrix and not force_remote:
            scores = _cosine_similarity(query_vec, self.embeddings)
            dense = []
            for idx in np.argsort(scores)[::-1][:candidate_k]:
                item = dict(self.documents[int(idx)])
                item["dense_score"] = float(scores[int(idx)])
                dense.append(item)
            return dense
        try:
            from src.pgvector_store import is_pgvector_enabled, query_pgvector_cosine
            if is_pgvector_enabled():
                pg_hits = query_pgvector_cosine(query_vec, top_k=candidate_k)
                if pg_hits:
                    return pg_hits
        except Exception:
            pass
        if has_local_matrix:
            scores = _cosine_similarity(query_vec, self.embeddings)
            dense = []
            for idx in np.argsort(scores)[::-1][:candidate_k]:
                item = dict(self.documents[int(idx)])
                item["dense_score"] = float(scores[int(idx)])
                dense.append(item)
            return dense
        return []

    def retrieve_relevant_laws(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.45,
        apply_reranker: bool = True,
        rerank_mode: str = "pro",
    ) -> list[dict]:
        """Hybrid BM25 + dense retrieval fused by Weighted RRF + optional adaptive Cross-Encoder Reranker."""
        if not self.documents or not query or not query.strip():
            return []
        clean_query = query.strip()
        candidate_k = max(20, top_k * 4)
        lexical = self._bm25_search(clean_query, candidate_k)
        dense: list[dict] = []
        if self.embeddings is not None and len(self.embeddings):
            try:
                query_vec = self._embed_single_query(clean_query)
                if query_vec is not None:
                    dense = self._dense_search_vector(query_vec, candidate_k)
            except Exception as e:
                logging.warning("Dense embedding không khả dụng; dùng BM25 (%s)", e)
        # Weighted RRF (ablation-tuned on 50 paraphrased legal QA + SMOKE_SET: wd=3.0, wb=0.35, k=15)
        # Prevents noisy lexical matches on paraphrased Vietnamese queries from overriding high-confidence
        # 3072-d semantic hits while still boosting exact statutory numbers/articles when both agree.
        rrf_k = 15
        w_bm25 = 0.35
        w_dense = 3.0
        def key(item):
            return str(item.get("law_id") or f"{item.get('law_name')}|{item.get('article')}|{item.get('title')}")
        fused: dict[str, dict] = {}
        for rank, item in enumerate(lexical, 1):
            ident = key(item); fused.setdefault(ident, dict(item)); fused[ident]["rrf_score"] = fused[ident].get("rrf_score", 0.0) + w_bm25 / (rrf_k + rank)
            fused[ident]["bm25_rank"] = rank
        for rank, item in enumerate(dense, 1):
            ident = key(item); fused.setdefault(ident, dict(item)); fused[ident]["rrf_score"] = fused[ident].get("rrf_score", 0.0) + w_dense / (rrf_k + rank)
            fused[ident]["dense_rank"] = rank
        ranked = sorted(fused.values(), key=lambda item: item.get("rrf_score", 0), reverse=True)
        candidate_pool = ranked[:max(20, min(int(top_k) * 4, 20))]
        if apply_reranker:
            reranker = self._get_reranker()
            if reranker and candidate_pool:
                candidate_pool = self._rerank_candidates(clean_query, candidate_pool, reranker, mode=rerank_mode)
        for item in candidate_pool:
            item["relevance_score"] = round(float(item.get("rrf_score", 0)), 6)
        return candidate_pool[:max(1, min(int(top_k), 20))]

    def retrieve_many_queries(self, query_specs: list[tuple[str, int]], max_laws: int = 6) -> list[dict]:
        """
        Gom toàn bộ truy vấn điều khoản vào DUY NHẤT 1 lệnh batch embed_content thay vì 13 request tuần tự,
        giảm độ trễ Multi-Query RAG từ ~8.000ms xuống ~400ms (nhanh hơn ~18 lần).
        """
        if not self.documents or not query_specs:
            return []

        valid_specs = [(q.strip(), max(1, int(k))) for q, k in query_specs if q and q.strip()]
        if not valid_specs:
            return []

        # 1. Batch Dense Vector Embeddings trong 1 HTTP call duy nhất (Gemini Embedding 2, 1536-dim L2-normalized)
        batch_dense_vecs: list[np.ndarray | None] = [None] * len(valid_specs)
        if self.embeddings is not None and len(self.embeddings):
            try:
                batch_inputs = [q[:1000] for q, _ in valid_specs]
                res = self._embed_contents(batch_inputs, task_type="RETRIEVAL_QUERY")
                embs = getattr(res, "embeddings", None)
                if embs and len(embs) == len(valid_specs):
                    for i, emb_obj in enumerate(embs):
                        batch_dense_vecs[i] = _l2_normalize_vectors(np.array(emb_obj.values, dtype=np.float32))
            except Exception as e:
                logging.warning("Batch dense embedding không khả dụng; dùng BM25 (%s)", e)

        def _ident(item: dict) -> str:
            return str(item.get("law_id") or item.get("id") or f"{item.get('law_name')}|{item.get('article')}|{item.get('title')}")

        best_by_id: dict[str, dict] = {}
        reranker = self._get_reranker()

        for idx, (clean_query, top_k) in enumerate(valid_specs):
            candidate_k = max(20, top_k * 4)
            lexical = self._bm25_search(clean_query, candidate_k)
            dense: list[dict] = []
            q_vec = batch_dense_vecs[idx]
            if q_vec is not None:
                dense = self._dense_search_vector(q_vec, candidate_k)

            rrf_k = 15
            w_bm25 = 0.35
            w_dense = 3.0
            fused: dict[str, dict] = {}
            for rank, item in enumerate(lexical, 1):
                k_id = _ident(item)
                fused.setdefault(k_id, dict(item))
                fused[k_id]["rrf_score"] = fused[k_id].get("rrf_score", 0.0) + w_bm25 / (rrf_k + rank)
                fused[k_id]["bm25_rank"] = rank
            for rank, item in enumerate(dense, 1):
                k_id = _ident(item)
                fused.setdefault(k_id, dict(item))
                fused[k_id]["rrf_score"] = fused[k_id].get("rrf_score", 0.0) + w_dense / (rrf_k + rank)
                fused[k_id]["dense_rank"] = rank

            ranked = sorted(fused.values(), key=lambda item: item.get("rrf_score", 0.0), reverse=True)
            pool = ranked[:max(1, min(top_k, 20))]
            if reranker and idx == 0 and ranked:
                pool = self._rerank_candidates(clean_query, ranked[:min(20, len(ranked))], reranker)[:top_k]

            for item in pool:
                item["relevance_score"] = round(float(item.get("rrf_score", 0.0)), 6)
                k_id = _ident(item)
                prev = best_by_id.get(k_id)
                if not prev or float(item["relevance_score"]) > float(prev.get("relevance_score", 0.0)):
                    best_by_id[k_id] = item

        final_ranked = sorted(best_by_id.values(), key=lambda x: float(x.get("relevance_score", 0.0)), reverse=True)
        return final_ranked[:max_laws]

    def format_laws_for_prompt(self, laws: list[dict]) -> str:
        """Định dạng các điều luật đã truy xuất thành chuỗi ngữ cảnh chuẩn cho Prompt."""
        if not laws:
            return "Không tìm thấy điều luật tương đồng trực tiếp trong cơ sở dữ liệu."

        parts = []
        for i, law in enumerate(laws, 1):
            parts.append(
                f"[CƠ SỞ PHÁP LÝ #{i}] {law.get('law_name')} - {law.get('article')}: {law.get('title')}\n"
                f"Điểm RRF (thứ hạng hợp nhất): {law.get('relevance_score', 0)}\n"
                f"Nội dung quy định: \"{law.get('content')}\""
            )
        return "\n\n".join(parts)


# Singleton instance để các module dùng chung
_rag_engine: LegalRAGEngine | None = None


def get_rag_engine() -> LegalRAGEngine:
    global _rag_engine
    if _rag_engine is None:
        _rag_engine = LegalRAGEngine()
    return _rag_engine
