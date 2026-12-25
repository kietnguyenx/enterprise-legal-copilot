"""
Pytest test isolation configuration:
Forces all unit & integration tests to run against an isolated temporary SQLite database
so running `pytest` locally NEVER writes synthetic test sessions into Production Supabase.
"""
import os
import tempfile
from pathlib import Path

_TEST_DB_PATH = Path(tempfile.gettempdir()) / "securedoc_pytest_isolated.db"
_TEST_STORE_PATH = Path(tempfile.gettempdir()) / "securedoc_pytest_sessions.json"
for _p in (_TEST_DB_PATH, _TEST_STORE_PATH):
    try:
        if _p.exists():
            _p.unlink()
    except OSError:
        pass

# Must be set before any test imports `src.database`, `src.config`, or `server`
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_TEST_DB_PATH.as_posix()}"
os.environ["PGVECTOR_ENABLED"] = "false"
os.environ["SECURED_STORE_PATH"] = str(_TEST_STORE_PATH)
