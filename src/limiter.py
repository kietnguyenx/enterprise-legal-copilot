"""
SecureDoc AI — Rate Limiting Configuration
Prevents DoS attacks and API quota abuse using slowapi with proxy-safe IP resolution.
"""
from fastapi import Request
from slowapi import Limiter


def get_real_client_ip(request: Request) -> str:
    """Lấy IP thực của client an toàn phía sau Cloudflare / Render Reverse Proxy (chống fake X-Forwarded-For)."""
    cf_ip = request.headers.get("CF-Connecting-IP", "").strip()
    if cf_ip:
        return cf_ip
    forwarded = request.headers.get("X-Forwarded-For", "").strip()
    if forwarded:
        # Proxy tin cậy (Render) luôn nối IP thật vào cuối chuỗi X-Forwarded-For
        parts = [p.strip() for p in forwarded.split(",") if p.strip()]
        if parts:
            return parts[-1]
    return request.client.host if request.client else "unknown"


limiter = Limiter(key_func=get_real_client_ip)
