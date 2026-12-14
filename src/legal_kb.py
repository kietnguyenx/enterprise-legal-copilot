# src/legal_kb.py — Legal Vector RAG Engine for SecureDoc AI
import os
import json
import pickle
import hashlib
import logging
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from google import genai

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
LAWS_DIR = BASE_DIR / "data" / "laws"
CACHE_PATH = LAWS_DIR / ".vector_cache.pkl"
EMBEDDING_MODEL = "gemini-embedding-001"


def _compute_laws_hash(files: list[Path]) -> str:
    """Tính mã băm MD5 của toàn bộ tệp luật để phát hiện thay đổi nội dung."""
    hasher = hashlib.md5()
    for f in sorted(files, key=lambda x: str(x)):
        if f.name.startswith("."):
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


class LegalRAGEngine:
    def __init__(self, laws_dir: Path = LAWS_DIR):
        self.laws_dir = Path(laws_dir)
        self.laws_dir.mkdir(parents=True, exist_ok=True)
        self.documents: list[dict] = []
        self.embeddings: np.ndarray | None = None
        self._bm25_tfs: list = []
        self._bm25_dfs: dict[str, int] = {}
        self._bm25_avgdl: float = 1.0
        self._client: genai.Client | None = None
        self._reranker = None
        self._reranker_unavailable = False
        self._ensure_loaded()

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

        for file_path in self.laws_dir.glob("*"):
            if file_path.name.startswith(".") or file_path.is_dir():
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
                            docs.append({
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
                                "source_file": file_path.name
                            })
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

    def _build_embeddings(self, docs: list[dict]) -> np.ndarray:
        """Tạo vector embeddings theo lô (batch) từ mô hình Gemini, tự retry khi chạm 429 rate-limit."""
        if not docs:
            return np.empty((0, 3072), dtype=np.float32)

        import re as _re
        import time as _time

        texts = [d["full_text"][:2000] for d in docs]
        partial_path = self.laws_dir / ".vector_partial.pkl"
        all_vecs: list = []
        start_idx = 0
        if partial_path.exists():
            try:
                with open(partial_path, "rb") as pf:
                    pdata = pickle.load(pf)
                if pdata.get("count") == len(texts) and isinstance(pdata.get("vecs"), list):
                    all_vecs = pdata["vecs"]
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
                    res = self.client.models.embed_content(
                        model=EMBEDDING_MODEL,
                        contents=batch,
                    )
                    if hasattr(res, "embeddings") and res.embeddings:
                        for emb in res.embeddings:
                            all_vecs.append(emb.values)
                    elif hasattr(res, "embedding") and res.embedding:
                        all_vecs.append(res.embedding.values)
                    last_err = None
                    try:
                        with open(partial_path, "wb") as pf:
                            pickle.dump({"count": len(texts), "vecs": all_vecs}, pf)
                    except OSError:
                        pass
                    print(f"[Embed] {len(all_vecs)}/{len(texts)} điều luật (batch {i // batch_size + 1}/{total_batches})", flush=True)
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
        return np.array(all_vecs, dtype=np.float32)

    def _ensure_loaded(self):
        """Tải từ cache hoặc tạo mới index nếu có thay đổi trong thư mục luật."""
        docs, files = self._read_all_law_files()
        current_hash = _compute_laws_hash(files)

        if CACHE_PATH.exists():
            try:
                with open(CACHE_PATH, "rb") as f:
                    cache_data = pickle.load(f)
                if cache_data.get("hash") == current_hash and len(cache_data.get("docs", [])) == len(docs):
                    self.documents = cache_data["docs"]
                    self.embeddings = cache_data["embeddings"]
                    self._build_bm25_index()
                    return
            except Exception as e:
                logging.warning(f"Cache vector không đọc được ({e}), tiến hành tái tạo...")

        # Tái tạo và lưu cache
        self.documents = docs
        self._build_bm25_index()
        if docs:
            try:
                self.embeddings = self._build_embeddings(docs)
            except Exception as e:
                logging.warning("Không thể tạo dense embeddings (%s); tạm thời dùng BM25 lexical search.", e)
                self.embeddings = np.empty((0, 3072), dtype=np.float32)
                return
        else:
            self.embeddings = np.empty((0, 3072), dtype=np.float32)

        try:
            with open(CACHE_PATH, "wb") as f:
                pickle.dump({
                    "hash": current_hash,
                    "docs": self.documents,
                    "embeddings": self.embeddings
                }, f)
        except OSError as e:
            logging.warning(f"Không thể ghi vector cache: {e}")

    def refresh(self):
        """Buộc làm mới chỉ mục vector khi có tài liệu hoặc URL mới nạp vào."""
        if CACHE_PATH.exists():
            try:
                CACHE_PATH.unlink()
            except OSError:
                pass
        self._ensure_loaded()

    @staticmethod
    def _tokens(text: str) -> list[str]:
        import re
        return [w for w in re.findall(r"[\w%]+", str(text).lower()) if len(w) > 1]

    def _build_bm25_index(self) -> None:
        """Tiền tính toán chỉ mục từ vựng BM25 1 lần trên RAM để tăng tốc Multi-Query RAG từ ~68ms xuống <2ms."""
        from collections import Counter
        if not self.documents:
            self._bm25_tfs, self._bm25_dfs, self._bm25_avgdl = [], {}, 1.0
            return
        corpus = [
            self._tokens(" ".join(str(d.get(k, "")) for k in ("law_name", "article", "title", "content")))
            for d in self.documents
        ]
        self._bm25_tfs = [(Counter(tokens), len(tokens)) for tokens in corpus]
        self._bm25_dfs = dict(Counter(t for tokens in corpus for t in set(tokens)))
        self._bm25_avgdl = sum(len(tokens) for tokens in corpus) / max(len(corpus), 1)

    def _bm25_search(self, query: str, top_k: int = 10) -> list[dict]:
        """BM25 lexical ranking (pre-indexed) preserving exact figures and legal terms."""
        q_tokens = self._tokens(query)
        if not q_tokens or not self.documents:
            return []
        if len(self._bm25_tfs) != len(self.documents):
            self._build_bm25_index()
        n = len(self.documents)
        avgdl = self._bm25_avgdl
        dfs = self._bm25_dfs
        q_terms = set(q_tokens)
        scored = []
        k1, b = 1.5, 0.75
        for idx, (tf, dl) in enumerate(self._bm25_tfs):
            score = 0.0
            for term in q_terms:
                freq = tf.get(term, 0)
                if not freq:
                    continue
                df = dfs.get(term, 0)
                idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
                score += float(idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * dl / max(avgdl, 1))))
            # exact numeric / percent tokens receive modest extra weight
            for term in q_terms:
                if any(ch.isdigit() for ch in term) and term in tf:
                    score += 1.5
            if score > 0:
                item = dict(self.documents[idx])
                item["bm25_score"] = float(score)
                scored.append((score, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def _get_reranker(self):
        """Load optional Vietnamese cross-encoder lazily; disable for this process on any load failure."""
        if self._reranker is not None or self._reranker_unavailable:
            return self._reranker
        model_name = os.getenv("LEGAL_RERANKER_MODEL", "itdainb/vietnamese-cross-encoder").strip()
        if not model_name or model_name.lower() in {"off", "none", "disabled"}:
            self._reranker_unavailable = True
            return None
        try:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(model_name, max_length=256, device=os.getenv("LEGAL_RERANKER_DEVICE") or None)
        except Exception as e:
            logging.warning("Cross-encoder không tải được; dùng thứ hạng RRF (%s)", e)
            self._reranker_unavailable = True
        return self._reranker

    @staticmethod
    def _rerank_candidates(query: str, candidates: list[dict], reranker) -> list[dict]:
        pairs = [(query[:1500], (item.get("full_text") or item.get("content") or "")[:3000]) for item in candidates]
        try:
            scores = reranker.predict(pairs, show_progress_bar=False)
            reranked = []
            for item, score in zip(candidates, scores):
                copy = dict(item)
                copy["reranker_score"] = float(score)
                reranked.append(copy)
            return sorted(reranked, key=lambda item: item["reranker_score"], reverse=True)
        except Exception as e:
            logging.warning("Cross-encoder scoring lỗi; dùng RRF (%s)", e)
            return candidates

    def retrieve_relevant_laws(self, query: str, top_k: int = 3, min_score: float = 0.45, apply_reranker: bool = True) -> list[dict]:
        """Hybrid BM25 + dense retrieval fused by Reciprocal Rank Fusion (k=60)."""
        if not self.documents or not query or not query.strip():
            return []
        clean_query = query.strip()
        candidate_k = max(20, top_k * 4)
        lexical = self._bm25_search(clean_query, candidate_k)
        dense: list[dict] = []
        if self.embeddings is not None and len(self.embeddings):
            try:
                res = self.client.models.embed_content(model=EMBEDDING_MODEL, contents=clean_query[:1000])
                if getattr(res, "embeddings", None):
                    query_vec = np.array(res.embeddings[0].values, dtype=np.float32)
                elif getattr(res, "embedding", None):
                    query_vec = np.array(res.embedding.values, dtype=np.float32)
                else:
                    query_vec = None
                if query_vec is not None:
                    scores = _cosine_similarity(query_vec, self.embeddings)
                    dense = []
                    for idx in np.argsort(scores)[::-1][:candidate_k]:
                        item = dict(self.documents[int(idx)])
                        item["dense_score"] = float(scores[int(idx)])
                        dense.append(item)
            except Exception as e:
                logging.warning("Dense embedding không khả dụng; dùng BM25 (%s)", e)
        # RRF uses stable identity, not object equality or source positions.
        def key(item):
            return str(item.get("law_id") or f"{item.get('law_name')}|{item.get('article')}|{item.get('title')}")
        fused: dict[str, dict] = {}
        for rank, item in enumerate(lexical, 1):
            ident = key(item); fused.setdefault(ident, dict(item)); fused[ident]["rrf_score"] = fused[ident].get("rrf_score", 0) + 1 / (60 + rank)
            fused[ident]["bm25_rank"] = rank
        for rank, item in enumerate(dense, 1):
            ident = key(item); fused.setdefault(ident, dict(item)); fused[ident]["rrf_score"] = fused[ident].get("rrf_score", 0) + 1 / (60 + rank)
            fused[ident]["dense_rank"] = rank
        ranked = sorted(fused.values(), key=lambda item: item.get("rrf_score", 0), reverse=True)
        candidate_pool = ranked[:max(20, min(int(top_k) * 4, 20))]
        if apply_reranker:
            reranker = self._get_reranker()
            if reranker and candidate_pool:
                candidate_pool = self._rerank_candidates(clean_query, candidate_pool, reranker)
        for item in candidate_pool:
            item["relevance_score"] = round(float(item.get("rrf_score", 0)), 6)
        return candidate_pool[:max(1, min(int(top_k), 20))]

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
