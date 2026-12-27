# server.py — Enterprise FastAPI Gateway for SecureDoc AI
"""
SecureDoc AI — Enterprise Legal AI Copilot & Risk Audit System
Modular API Gateway orchestrating Clean Architecture Routers, Static Web Assets, and Database Lifespan.
"""
from contextlib import asynccontextmanager
import logging
import os
import uuid
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from slowapi.errors import RateLimitExceeded
from slowapi import _rate_limit_exceeded_handler

from src.config import WEB_DIR, is_production_env


def _init_optional_sentry() -> bool:
    """Kích hoạt tự động giám sát lỗi Sentry khi có SENTRY_DSN trong biến môi trường (0 overhead khi tắt)."""
    dsn = os.getenv("SENTRY_DSN", "").strip().strip('"').strip("'")
    if not dsn or dsn.lower().startswith(("your_", "replace_", "changeme")):
        return False
    try:
        import sentry_sdk
        sentry_sdk.init(
            dsn=dsn,
            environment=os.getenv("ENVIRONMENT", "production" if is_production_env() else "development"),
            traces_sample_rate=float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "0.1")),
            send_default_pii=False,
        )
        logging.info("✅ Sentry error monitoring enabled.")
        return True
    except Exception as exc:
        logging.warning("Sentry chưa khả dụng (%s), tiếp tục chạy không cần Sentry.", exc)
        return False


SENTRY_ENABLED = _init_optional_sentry()
from src.database import init_db
from src.services.session_service import hydrate_sessions_from_db
from src.limiter import limiter
from src.routers import (
    analytics_router,
    sessions_router,
    audit_router,
    feedback_router,
    laws_router,
    workspace_router,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Khởi tạo kết nối cơ sở dữ liệu và nạp lại lịch sử phiên làm việc khi máy chủ khởi động"""
    await init_db()
    await hydrate_sessions_from_db()
    yield


# Trên môi trường Production (Render / Docker), tắt Swagger /docs, /redoc và /openapi.json để không lộ cấu trúc API
IS_PRODUCTION = is_production_env()
ENABLE_API_DOCS = os.getenv("ENABLE_API_DOCS", "false" if IS_PRODUCTION else "true").lower() == "true"

# Khởi tạo ứng dụng FastAPI chính
app = FastAPI(
    title="SecureDoc AI - Enterprise Legal Copilot",
    description="Enterprise-grade Compound AI System for Automated Contract Risk Auditing",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs" if ENABLE_API_DOCS else None,
    redoc_url="/redoc" if ENABLE_API_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_API_DOCS else None,
)

# Cấu hình Rate Limiting chống DoS Throttling
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


@app.middleware("http")
async def enterprise_security_headers_middleware(request: Request, call_next):
    """Bổ sung chuẩn HTTP Security Headers (OWASP) & X-Request-ID tracing cho mọi response."""
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    response = await call_next(request)
    response.headers.setdefault("X-Request-ID", req_id)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "geolocation=(), microphone=(), camera=()")
    if IS_PRODUCTION or request.url.scheme == "https":
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response

# Gắn thư mục tĩnh phục vụ giao diện Web Single Page Application (Olympus Cosmic)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/", tags=["Root"])
def index():
    """Phục vụ trang chủ giao diện web (tắt cache trình duyệt để luôn nhận bản mới nhất)"""
    return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-store, no-cache, must-revalidate"})

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """Phục vụ favicon website hoặc trả về 204 nếu chưa có file"""
    icon_path = WEB_DIR / "favicon.ico"
    if icon_path.exists():
        return FileResponse(icon_path)
    return Response(status_code=204)

@app.get("/auth", tags=["Auth"])
@app.get("/login", tags=["Auth"])
@app.get("/register", tags=["Auth"])
@app.get("/forgot-password", tags=["Auth"])
def auth_page():
    """Phục vụ giao diện xác thực (Đăng nhập, Đăng ký, Quên mật khẩu)"""
    return FileResponse(WEB_DIR / "auth.html", headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


# Đăng ký các APIRouter phân tách theo miền nghiệp vụ (Domain-Driven Design)
app.include_router(analytics_router)
app.include_router(sessions_router)
app.include_router(audit_router)
app.include_router(feedback_router)
app.include_router(laws_router)
app.include_router(workspace_router)


@app.get("/{full_path:path}", include_in_schema=False)
def catch_all_redirect(full_path: str):
    """Mọi đường dẫn lạ ngoài web chính (trừ /api và /static) sẽ tự động đưa về trang chủ."""
    if full_path.startswith(("api/", "static/")):
        raise HTTPException(status_code=404, detail="Not Found")
    return RedirectResponse(url="/", status_code=302)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)
