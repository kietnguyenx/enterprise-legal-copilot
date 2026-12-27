"""
SecureDoc AI — One-Command Supabase pgvector Migration Script
Đồng bộ toàn bộ 591+ điều luật Bộ Tư pháp & vector 1536 chiều (Gemini Embedding 2 Matryoshka + HNSW index) lên Supabase PostgreSQL (pgvector).

Cách dùng:
  1. Bật extension `vector` trên Supabase Dashboard (Database -> Extensions -> vector) hoặc chạy SQL in ra bởi:
       python scripts/migrate_pgvector.py --print-sql
  2. Chạy lệnh đồng bộ (yêu cầu DATABASE_URL trỏ tới Supabase PostgreSQL trong .env):
       python scripts/migrate_pgvector.py
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv

load_dotenv(ROOT_DIR / ".env")

from src.legal_kb import get_rag_engine
from src.pgvector_store import PGVECTOR_DDL_SQL, async_sync_articles_to_pgvector


def main() -> int:
    parser = argparse.ArgumentParser(description="Migrate SecureDoc AI Legal Vector KB to Supabase pgvector.")
    parser.add_argument("--print-sql", action="store_true", help="In câu lệnh SQL để chạy trong Supabase SQL Editor.")
    args = parser.parse_args()

    if args.print_sql:
        print(PGVECTOR_DDL_SQL)
        return 0

    db_url = os.getenv("DATABASE_URL", "").strip()
    if not db_url.lower().startswith(("postgres://", "postgresql://", "postgresql+asyncpg://")):
        print("❌ Chưa cấu hình DATABASE_URL trỏ tới PostgreSQL/Supabase trong .env.")
        return 1

    rag = get_rag_engine()
    if not rag.documents or rag.embeddings is None:
        print("❌ Kho vector cục bộ chưa sẵn sàng embeddings. Hãy chạy build index trước.")
        return 1

    print(f"⏳ Đang đồng bộ {len(rag.documents)} điều luật (dim={rag.embeddings.shape[1]}) lên Supabase pgvector...")
    synced = asyncio.run(async_sync_articles_to_pgvector(rag.documents, rag.embeddings))
    print(f"✅ Hoàn tất! Đã đồng bộ {synced} điều luật vào bảng `legal_articles_vec` trên Supabase.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
