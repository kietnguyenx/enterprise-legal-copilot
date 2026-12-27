# src/pgvector_store.py — Optional Supabase PostgreSQL pgvector Cloud Store
"""
Kho lưu trữ Vector RAG bền vững trên Supabase PostgreSQL (`pgvector`) cho SecureDoc AI:
- Bật tự động khi `PGVECTOR_ENABLED=true` và `DATABASE_URL` là PostgreSQL (Supabase).
- Không cần cài thêm thư viện ngoài (dùng trực tiếp SQLAlchemy Async + asyncpg đã có sẵn).
- Tự động fallback tức thì về in-memory NumPy/BM25 nếu PostgreSQL chưa bật extension `vector` hoặc offline.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import threading
from typing import Any

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

logger = logging.getLogger("securedoc.pgvector")

PGVECTOR_TABLE = "legal_articles_vec"
SEMANTIC_CACHE_TABLE = "semantic_cache_vec"
PGVECTOR_DIM = int(os.getenv("EMBEDDING_DIM", "1536") or "1536")

PGVECTOR_DDL_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS {PGVECTOR_TABLE} (
    id TEXT PRIMARY KEY,
    law_name TEXT NOT NULL,
    article TEXT NOT NULL,
    title TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'law',
    content TEXT NOT NULL,
    embedding vector({PGVECTOR_DIM}) NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_{PGVECTOR_TABLE}_hnsw
ON {PGVECTOR_TABLE} USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS {SEMANTIC_CACHE_TABLE} (
    id TEXT PRIMARY KEY,
    doc_hash TEXT NOT NULL,
    legal_sig_hash TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    embedding vector({PGVECTOR_DIM}) NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_{SEMANTIC_CACHE_TABLE}_lookup
ON {SEMANTIC_CACHE_TABLE} (doc_hash, legal_sig_hash);

CREATE INDEX IF NOT EXISTS idx_{SEMANTIC_CACHE_TABLE}_hnsw
ON {SEMANTIC_CACHE_TABLE} USING hnsw (embedding vector_cosine_ops);
""".strip()


def _is_postgres_url(url: str) -> bool:
    u = (url or "").strip().lower()
    return u.startswith(("postgres://", "postgresql://", "postgresql+asyncpg://"))


def is_pgvector_enabled() -> bool:
    flag = os.getenv("PGVECTOR_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
    if not flag:
        return False
    return _is_postgres_url(os.getenv("DATABASE_URL", ""))


def _vec_to_pg_literal(vec: np.ndarray | list[float]) -> str:
    arr = vec.tolist() if isinstance(vec, np.ndarray) else list(vec)
    return "[" + ",".join(f"{float(v):.7g}" for v in arr) + "]"


def _article_pk(doc: dict[str, Any]) -> str:
    raw = str(doc.get("law_id") or doc.get("id") or f"{doc.get('law_name', '')}|{doc.get('article', '')}|{doc.get('title', '')}")
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]


def _normalized_pg_url() -> str:
    raw = os.getenv("DATABASE_URL", "").strip()
    if raw.startswith("postgres://"):
        return raw.replace("postgres://", "postgresql+asyncpg://", 1)
    if raw.startswith("postgresql://") and "+asyncpg" not in raw:
        return raw.replace("postgresql://", "postgresql+asyncpg://", 1)
    return raw


def _make_isolated_pg_engine():
    """Tạo async engine dùng NullPool riêng cho mỗi event loop (tránh lỗi cross-loop của asyncpg trong worker thread)."""
    return create_async_engine(_normalized_pg_url(), echo=False, poolclass=NullPool)


def _run_async(coro):
    """Chạy coroutine an toàn kể cả khi được gọi từ bên trong event loop FastAPI."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    out: list[Any] = []
    err: list[BaseException] = []

    def _worker():
        try:
            out.append(asyncio.run(coro))
        except BaseException as exc:
            err.append(exc)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join()
    if err:
        raise err[0]
    return out[0]


async def ensure_pgvector_schema(*, target_engine=None, recreate_on_dim_mismatch: bool = False) -> bool:
    """Tạo extension `vector`, bảng `legal_articles_vec` (1536-dim Matryoshka) và chỉ mục HNSW trên Supabase PostgreSQL."""
    if not _is_postgres_url(os.getenv("DATABASE_URL", "")):
        return False
    if target_engine is None:
        from src.database import engine as target_engine
    async with target_engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        if recreate_on_dim_mismatch:
            dim_res = await conn.execute(
                text(
                    """
                    SELECT format_type(a.atttypid, a.atttypmod) AS col_type
                    FROM pg_attribute a
                    JOIN pg_class c ON a.attrelid = c.oid
                    WHERE c.relname = :tbl AND a.attname = 'embedding' AND a.attnum > 0
                    """
                ),
                {"tbl": PGVECTOR_TABLE},
            )
            row = dim_res.first()
            if row and row[0] and f"vector({PGVECTOR_DIM})" not in str(row[0]):
                logger.info("♻️ Phát hiện lệch số chiều pgvector (%s -> vector(%d)), tạo lại bảng để đồng bộ sạch.", row[0], PGVECTOR_DIM)
                await conn.execute(text(f"DROP TABLE IF EXISTS {PGVECTOR_TABLE}"))
        await conn.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS {PGVECTOR_TABLE} (
                    id TEXT PRIMARY KEY,
                    law_name TEXT NOT NULL,
                    article TEXT NOT NULL,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'law',
                    content TEXT NOT NULL,
                    embedding vector({PGVECTOR_DIM}) NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
        )
        await conn.execute(
            text(
                f"""
                CREATE INDEX IF NOT EXISTS idx_{PGVECTOR_TABLE}_hnsw
                ON {PGVECTOR_TABLE} USING hnsw (embedding vector_cosine_ops)
                """
            )
        )
    return True


async def async_sync_articles_to_pgvector(documents: list[dict[str, Any]], embeddings: np.ndarray, *, isolated: bool = False) -> int:
    """Đồng bộ idempotent toàn bộ điều luật và vector 1536 chiều (Gemini Embedding 2 + HNSW) lên Supabase pgvector."""
    if not documents or embeddings is None or len(documents) != len(embeddings):
        return 0
    local_engine = _make_isolated_pg_engine() if isolated else None
    try:
        if local_engine is not None:
            target_engine = local_engine
        else:
            from src.database import engine as target_engine
        await ensure_pgvector_schema(target_engine=target_engine, recreate_on_dim_mismatch=True)

        upsert_sql = text(
            f"""
            INSERT INTO {PGVECTOR_TABLE} (id, law_name, article, title, category, content, embedding, updated_at)
            VALUES (:id, :law_name, :article, :title, :category, :content, CAST(:embedding AS vector), NOW())
            ON CONFLICT (id) DO UPDATE SET
                law_name = EXCLUDED.law_name,
                article = EXCLUDED.article,
                title = EXCLUDED.title,
                category = EXCLUDED.category,
                content = EXCLUDED.content,
                embedding = EXCLUDED.embedding,
                updated_at = NOW()
            """
        )

        synced = 0
        batch_size = 50
        async with target_engine.begin() as conn:
            for start in range(0, len(documents), batch_size):
                batch_params = []
                for doc, vec in zip(documents[start : start + batch_size], embeddings[start : start + batch_size]):
                    batch_params.append(
                        {
                            "id": _article_pk(doc),
                            "law_name": str(doc.get("law_name") or "Văn bản pháp lý"),
                            "article": str(doc.get("article") or ""),
                            "title": str(doc.get("title") or ""),
                            "category": str(doc.get("category") or "law"),
                            "content": str(doc.get("content") or ""),
                            "embedding": _vec_to_pg_literal(vec),
                        }
                    )
                await conn.execute(upsert_sql, batch_params)
                synced += len(batch_params)
        logger.info("✅ Đã đồng bộ %d điều luật lên Supabase pgvector (%s).", synced, PGVECTOR_TABLE)
        return synced
    finally:
        if local_engine is not None:
            await local_engine.dispose()


async def async_query_pgvector_cosine(query_vec: np.ndarray, top_k: int = 20, *, isolated: bool = False) -> list[dict[str, Any]]:
    """Truy vấn Top-K điều luật gần nhất bằng toán tử khoảng cách Cosine (<=>) trực tiếp trên Supabase pgvector."""
    if not is_pgvector_enabled():
        return []

    q_lit = _vec_to_pg_literal(query_vec)
    sql = text(
        f"""
        SELECT id, law_name, article, title, category, content,
               (1 - (embedding <=> CAST(:qvec AS vector))) AS dense_score
        FROM {PGVECTOR_TABLE}
        ORDER BY embedding <=> CAST(:qvec AS vector)
        LIMIT :lim
        """
    )
    local_engine = _make_isolated_pg_engine() if isolated else None
    try:
        if local_engine is not None:
            target_engine = local_engine
        else:
            from src.database import engine as target_engine
        async with target_engine.connect() as conn:
            res = await conn.execute(sql, {"qvec": q_lit, "lim": max(1, min(int(top_k), 50))})
            rows = res.mappings().all()
        return [
            {
                "id": r["id"],
                "law_id": r["id"],
                "law_name": r["law_name"],
                "article": r["article"],
                "title": r["title"],
                "category": r["category"],
                "content": r["content"],
                "dense_score": float(r["dense_score"] or 0.0),
            }
            for r in rows
        ]
    except Exception as exc:
        logger.debug("Supabase pgvector query bỏ qua, fallback in-memory (%s)", exc)
        return []
    finally:
        if local_engine is not None:
            await local_engine.dispose()


def query_pgvector_cosine(query_vec: np.ndarray, top_k: int = 20) -> list[dict[str, Any]]:
    if not is_pgvector_enabled():
        return []
    try:
        return _run_async(async_query_pgvector_cosine(query_vec, top_k=top_k, isolated=True))
    except Exception as exc:
        logger.debug("pgvector sync wrapper fallback (%s)", exc)
        return []


def sync_articles_to_pgvector_background(documents: list[dict[str, Any]], embeddings: np.ndarray | None) -> None:
    """Đẩy đồng bộ ngầm lên Supabase pgvector khi có cập nhật luật mà không làm chậm request."""
    if not is_pgvector_enabled() or not documents or embeddings is None:
        return

    def _job():
        try:
            _run_async(async_sync_articles_to_pgvector(documents, embeddings, isolated=True))
        except Exception as exc:
            logger.warning("Đồng bộ ngầm Supabase pgvector thất bại (%s)", exc)

    threading.Thread(target=_job, daemon=True).start()


# ============================================================
# Persistent L2 Vector Semantic Cache (Supabase pgvector HNSW)
# ============================================================

_SEMANTIC_CACHE_SCHEMA_READY = False
_SEMANTIC_CACHE_SCHEMA_LOCK = threading.Lock()


async def async_ensure_semantic_cache_schema(*, target_engine=None) -> bool:
    """Đảm bảo bảng semantic_cache_vec + chỉ mục HNSW tồn tại trên Supabase PostgreSQL."""
    global _SEMANTIC_CACHE_SCHEMA_READY
    if not _is_postgres_url(os.getenv("DATABASE_URL", "")):
        return False
    local_engine = _make_isolated_pg_engine() if target_engine is None else None
    eng = local_engine or target_engine
    try:
        async with eng.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.execute(
                text(
                    f"""
                    CREATE TABLE IF NOT EXISTS {SEMANTIC_CACHE_TABLE} (
                        id TEXT PRIMARY KEY,
                        doc_hash TEXT NOT NULL,
                        legal_sig_hash TEXT NOT NULL,
                        question TEXT NOT NULL,
                        answer TEXT NOT NULL,
                        embedding vector({PGVECTOR_DIM}) NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                )
            )
            await conn.execute(
                text(
                    f"""
                    CREATE INDEX IF NOT EXISTS idx_{SEMANTIC_CACHE_TABLE}_lookup
                    ON {SEMANTIC_CACHE_TABLE} (doc_hash, legal_sig_hash)
                    """
                )
            )
            await conn.execute(
                text(
                    f"""
                    CREATE INDEX IF NOT EXISTS idx_{SEMANTIC_CACHE_TABLE}_hnsw
                    ON {SEMANTIC_CACHE_TABLE} USING hnsw (embedding vector_cosine_ops)
                    """
                )
            )
        with _SEMANTIC_CACHE_SCHEMA_LOCK:
            _SEMANTIC_CACHE_SCHEMA_READY = True
        return True
    finally:
        if local_engine is not None:
            await local_engine.dispose()


async def async_pgvector_cache_get(
    doc_hash: str,
    legal_sig_hash: str,
    query_vec: np.ndarray,
    *,
    threshold: float = 0.92,
) -> tuple[str, float] | None:
    """Truy vấn L2 Persistent Semantic Cache trên Supabase pgvector (lọc cứng legal_sig_hash = 0% False Hit)."""
    if not is_pgvector_enabled():
        return None
    local_engine = _make_isolated_pg_engine()
    try:
        if not _SEMANTIC_CACHE_SCHEMA_READY:
            await async_ensure_semantic_cache_schema(target_engine=local_engine)
        q_lit = _vec_to_pg_literal(query_vec)
        sql = text(
            f"""
            SELECT answer, (1 - (embedding <=> CAST(:qvec AS vector))) AS sim
            FROM {SEMANTIC_CACHE_TABLE}
            WHERE doc_hash = :dh AND legal_sig_hash = :lsh
            ORDER BY embedding <=> CAST(:qvec AS vector)
            LIMIT 1
            """
        )
        async with local_engine.connect() as conn:
            res = await conn.execute(sql, {"qvec": q_lit, "dh": doc_hash, "lsh": legal_sig_hash})
            row = res.mappings().first()
        if row and float(row["sim"] or 0.0) >= threshold:
            return str(row["answer"]), round(float(row["sim"]), 3)
        return None
    except Exception as exc:
        logger.debug("L2 pgvector semantic cache get bỏ qua (%s)", exc)
        return None
    finally:
        await local_engine.dispose()


async def async_pgvector_cache_set(
    doc_hash: str,
    legal_sig_hash: str,
    question: str,
    answer: str,
    query_vec: np.ndarray,
) -> bool:
    if not is_pgvector_enabled():
        return False
    local_engine = _make_isolated_pg_engine()
    try:
        if not _SEMANTIC_CACHE_SCHEMA_READY:
            await async_ensure_semantic_cache_schema(target_engine=local_engine)
        pk = hashlib.sha256(f"{doc_hash}::{legal_sig_hash}::{question.strip().lower()}".encode("utf-8")).hexdigest()[:32]
        sql = text(
            f"""
            INSERT INTO {SEMANTIC_CACHE_TABLE} (id, doc_hash, legal_sig_hash, question, answer, embedding, updated_at)
            VALUES (:id, :dh, :lsh, :q, :a, CAST(:emb AS vector), NOW())
            ON CONFLICT (id) DO UPDATE SET
                answer = EXCLUDED.answer,
                embedding = EXCLUDED.embedding,
                updated_at = NOW()
            """
        )
        async with local_engine.begin() as conn:
            await conn.execute(
                sql,
                {
                    "id": pk,
                    "dh": doc_hash,
                    "lsh": legal_sig_hash,
                    "q": question[:2000],
                    "a": answer,
                    "emb": _vec_to_pg_literal(query_vec),
                },
            )
        return True
    except Exception as exc:
        logger.debug("L2 pgvector semantic cache set bỏ qua (%s)", exc)
        return False
    finally:
        await local_engine.dispose()


async def async_pgvector_cache_clear() -> bool:
    if not is_pgvector_enabled():
        return False
    local_engine = _make_isolated_pg_engine()
    try:
        async with local_engine.begin() as conn:
            await conn.execute(text(f"DELETE FROM {SEMANTIC_CACHE_TABLE}"))
        return True
    except Exception as exc:
        logger.debug("L2 pgvector semantic cache clear bỏ qua (%s)", exc)
        return False
    finally:
        await local_engine.dispose()


def pgvector_cache_get(doc_hash: str, legal_sig_hash: str, query_vec: np.ndarray, *, threshold: float = 0.92) -> tuple[str, float] | None:
    if not is_pgvector_enabled():
        return None
    try:
        return _run_async(async_pgvector_cache_get(doc_hash, legal_sig_hash, query_vec, threshold=threshold))
    except Exception:
        return None


def pgvector_cache_set_background(doc_hash: str, legal_sig_hash: str, question: str, answer: str, query_vec: np.ndarray) -> None:
    if not is_pgvector_enabled():
        return

    def _job():
        try:
            _run_async(async_pgvector_cache_set(doc_hash, legal_sig_hash, question, answer, query_vec))
        except Exception:
            pass

    threading.Thread(target=_job, daemon=True).start()


def pgvector_cache_clear_background() -> None:
    if not is_pgvector_enabled():
        return

    def _job():
        try:
            _run_async(async_pgvector_cache_clear())
        except Exception:
            pass

    threading.Thread(target=_job, daemon=True).start()


async def get_pgvector_status() -> dict[str, Any]:
    """Báo cáo trạng thái Supabase pgvector cho endpoint /api/health (Admin)."""
    enabled = is_pgvector_enabled()
    if not enabled:
        return {"enabled": False, "mode": "in-memory-hybrid", "table": PGVECTOR_TABLE, "rows": 0}
    try:
        from src.database import engine
        async with engine.connect() as conn:
            res = await conn.execute(text(f"SELECT COUNT(*) FROM {PGVECTOR_TABLE}"))
            rows = int(res.scalar() or 0)
        return {"enabled": True, "mode": "supabase-pgvector", "table": PGVECTOR_TABLE, "rows": rows}
    except Exception as exc:
        return {"enabled": True, "mode": "fallback-in-memory", "table": PGVECTOR_TABLE, "rows": 0, "detail": str(exc)[:120]}
