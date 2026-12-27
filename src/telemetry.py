# src/telemetry.py — AI Observability, Token/Latency Tracing & Optional Langfuse Integration
"""
Hệ thống giám sát chỉ số AI (AI Observability) cho SecureDoc AI:
- Đo lường Input Tokens, Output Tokens, ước tính chi phí USD ($).
- Theo dõi độ trễ chi tiết (p50, p95 Latency Tracing) cho từng bước trong pipeline.
- Hỗ trợ tích hợp tùy chọn Langfuse Tracing (bật tự động khi cấu hình LANGFUSE_PUBLIC_KEY & LANGFUSE_SECRET_KEY)
  với đầy đủ span cây phân cấp (ETL/OCR -> PII Redact -> Semantic Cache -> Hybrid RAG + Rerank -> Auditor LLM -> Red-Team -> Verifier).
"""

from __future__ import annotations

import os
import time
import json
import uuid
import base64
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional

import httpx

logger = logging.getLogger("securedoc.telemetry")

TELEMETRY_FILE = Path(__file__).parent.parent / "data" / ".telemetry_stats.json"

# Bảng giá chuẩn Google Gemini Cloud API, NVIDIA NIM Free, OpenRouter Free, Cohere & Local Ollama (per 1,000,000 tokens)
GEMINI_PRICING = {
    "gemini-3.5-flash": {"input_per_m": 0.075, "output_per_m": 0.30},
    "gemini-3.8-flash": {"input_per_m": 0.10, "output_per_m": 0.40},
    "gemini-3.5-flash-lite": {"input_per_m": 0.0375, "output_per_m": 0.15},
    "qwen/qwen4-35b-a3b": {"input_per_m": 0.0, "output_per_m": 0.0},  # NVIDIA NIM Free Prototyping
    "moonshotai/kimi-k3.1-pro": {"input_per_m": 0.0, "output_per_m": 0.0},
    "z-ai/glm-5.3-flash": {"input_per_m": 0.0, "output_per_m": 0.0},
    "nvidia/llama-3.1-nemotron-safety-guard-8b-v3": {"input_per_m": 0.0, "output_per_m": 0.0},
    "fastino/gliner2-pii": {"input_per_m": 0.0, "output_per_m": 0.0},
    "google/gemma-4-31b-it:free": {"input_per_m": 0.0, "output_per_m": 0.0},
    "openrouter/free": {"input_per_m": 0.0, "output_per_m": 0.0},
    "command-a-plus-05-2026": {"input_per_m": 0.0, "output_per_m": 0.0},  # Cohere Trial = $0
    "command-a-03-2025": {"input_per_m": 0.0, "output_per_m": 0.0},
    "ollama:qwen3.5": {"input_per_m": 0.0, "output_per_m": 0.0},  # Local Ollama = $0
    "qwen3.5:local": {"input_per_m": 0.0, "output_per_m": 0.0},
}

_NVIDIA_MODEL_SET = {
    "qwen/qwen4-35b-a3b",
    "moonshotai/kimi-k3.1-pro",
    "z-ai/glm-5.3-flash",
    "nvidia/llama-3.1-nemotron-safety-guard-8b-v3",
    "fastino/gliner2-pii",
}


def infer_provider(model_name: str | None) -> str:
    """Suy luận nhà cung cấp LLM từ định danh model."""
    m = (model_name or "").strip().lower()
    if m in _NVIDIA_MODEL_SET or m.startswith(("nvidia/", "fastino/", "moonshotai/")):
        return "nvidia"
    if m.startswith("ollama") or m in {"qwen3.5", "qwen3.5:latest", "qwen3.5:local", "qwen2.5:latest"}:
        return "ollama"
    if m.startswith("command-"):
        return "cohere"
    if "/" in m or m.endswith(":free"):
        return "openrouter"
    return "gemini"


def _is_valid_key(val: str) -> bool:
    v = (val or "").strip()
    return bool(v) and not v.lower().startswith(("your_", "replace_", "changeme", "dummy"))


def get_langfuse_config() -> tuple[str, str, str]:
    """Đọc cấu hình Langfuse từ biến môi trường (tự lọc dấu ngoặc kép thừa khi dán từ .env lên Render)."""
    pub = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip().strip('"').strip("'")
    sec = os.getenv("LANGFUSE_SECRET_KEY", "").strip().strip('"').strip("'")
    host = (os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or "https://cloud.langfuse.com").strip().strip('"').strip("'").rstrip("/")
    return pub, sec, host


def is_langfuse_enabled() -> bool:
    pub, sec, _ = get_langfuse_config()
    return _is_valid_key(pub) and _is_valid_key(sec)


def _iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _dispatch_langfuse_batch(batch_events: list[dict], pub_key: str, sec_key: str, host: str) -> bool:
    """Gửi lô sự kiện trace/span/generation lên Langfuse Ingestion API (chạy bất đồng bộ trên background thread)."""
    token = base64.b64encode(f"{pub_key}:{sec_key}".encode("utf-8")).decode("ascii")
    headers = {
        "Authorization": f"Basic {token}",
        "Content-Type": "application/json",
        "User-Agent": "SecureDoc-AI-LangfuseTracer/2.1",
    }
    try:
        with httpx.Client(timeout=6.0) as client:
            resp = client.post(f"{host}/api/public/ingestion", headers=headers, json={"batch": batch_events})
            return resp.status_code in (200, 201, 207)
    except Exception as exc:
        logger.debug("Langfuse background ingestion bỏ qua do mạng/cấu hình: %s", exc)
        return False


class AuditTraceContext:
    """
    Bộ thu thập Span phân cấp cho 1 phiên Audit hoặc Chat:
    ETL/OCR -> PII Redact -> Semantic Cache -> Hybrid RAG + Rerank -> Auditor LLM -> Red-Team Agent -> Citation Verifier.
    Tự động đẩy lên Langfuse nếu bật LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY, tốn 0MB RAM phụ thuộc khi tắt.
    """

    def __init__(
        self,
        name: str,
        *,
        prompt_version: str = "v2.1",
        perspective_lens: str = "neutral",
        model_name: str = "gemini-3.5-flash",
        cache_hit: bool = False,
        session_id: str | None = None,
        user_id: str | None = None,
    ):
        self.trace_id = uuid.uuid4().hex
        self.name = name
        self.prompt_version = prompt_version
        self.perspective_lens = perspective_lens
        self.model_name = model_name
        self.provider = infer_provider(model_name)
        self.cache_hit = cache_hit
        self.session_id = session_id
        self.user_id = user_id
        self.start_ts = time.time()
        self.end_ts: float | None = None
        self.spans: list[dict[str, Any]] = []
        self.extra_metadata: dict[str, Any] = {}

    @property
    def tags(self) -> list[str]:
        return [
            f"prompt:{self.prompt_version}",
            f"lens:{self.perspective_lens}",
            f"provider:{self.provider}",
            f"cache_hit:{str(self.cache_hit).lower()}",
        ]

    def add_span(
        self,
        step_name: str,
        *,
        duration_ms: float,
        kind: str = "SPAN",
        model: str | None = None,
        input_preview: str = "",
        output_preview: str = "",
        metadata: dict[str, Any] | None = None,
        start_ts: float | None = None,
    ) -> dict[str, Any]:
        end_t = time.time()
        start_t = start_ts if start_ts is not None else max(self.start_ts, end_t - max(0.0, duration_ms) / 1000.0)
        span_item = {
            "id": uuid.uuid4().hex[:16],
            "name": step_name,
            "kind": kind,  # "SPAN" | "GENERATION"
            "model": model,
            "start_ts": start_t,
            "end_ts": end_t,
            "duration_ms": round(float(duration_ms), 2),
            "input_preview": str(input_preview)[:400] if input_preview else "",
            "output_preview": str(output_preview)[:400] if output_preview else "",
            "metadata": metadata or {},
        }
        self.spans.append(span_item)
        return span_item

    def to_langfuse_events(self) -> list[dict[str, Any]]:
        """Chuyển đổi cây trace sang chuẩn sự kiện Langfuse Public Ingestion API."""
        now_iso = _iso_utc(self.end_ts or time.time())
        meta = {
            "prompt_version": self.prompt_version,
            "perspective_lens": self.perspective_lens,
            "provider": self.provider,
            "model": self.model_name,
            "cache_hit": self.cache_hit,
            **self.extra_metadata,
        }
        events: list[dict[str, Any]] = [
            {
                "id": uuid.uuid4().hex,
                "timestamp": now_iso,
                "type": "trace-create",
                "body": {
                    "id": self.trace_id,
                    "timestamp": _iso_utc(self.start_ts),
                    "name": self.name,
                    "userId": self.user_id,
                    "sessionId": self.session_id,
                    "tags": self.tags,
                    "metadata": meta,
                },
            }
        ]
        for sp in self.spans:
            is_gen = sp["kind"] == "GENERATION"
            body: dict[str, Any] = {
                "id": sp["id"],
                "traceId": self.trace_id,
                "name": sp["name"],
                "startTime": _iso_utc(sp["start_ts"]),
                "endTime": _iso_utc(sp["end_ts"]),
                "metadata": sp["metadata"],
            }
            if sp["input_preview"]:
                body["input"] = sp["input_preview"]
            if sp["output_preview"]:
                body["output"] = sp["output_preview"]
            if is_gen:
                body["model"] = sp["model"] or self.model_name
            events.append(
                {
                    "id": uuid.uuid4().hex,
                    "timestamp": _iso_utc(sp["end_ts"]),
                    "type": "generation-create" if is_gen else "span-create",
                    "body": body,
                }
            )
        return events

    def finish(self, *, sync_flush: bool = False, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        self.end_ts = time.time()
        if metadata:
            self.extra_metadata.update(metadata)

        summary = {
            "trace_id": self.trace_id,
            "name": self.name,
            "prompt_version": self.prompt_version,
            "perspective_lens": self.perspective_lens,
            "provider": self.provider,
            "model": self.model_name,
            "cache_hit": self.cache_hit,
            "tags": self.tags,
            "total_duration_ms": round((self.end_ts - self.start_ts) * 1000.0, 2),
            "spans": [
                {"name": s["name"], "kind": s["kind"], "duration_ms": s["duration_ms"], "metadata": s["metadata"]}
                for s in self.spans
            ],
            "timestamp": self.end_ts,
        }
        get_telemetry().record_trace_summary(summary)

        if is_langfuse_enabled():
            pub, sec, host = get_langfuse_config()
            batch = self.to_langfuse_events()
            if sync_flush:
                summary["langfuse_flushed"] = _dispatch_langfuse_batch(batch, pub, sec, host)
            else:
                threading.Thread(
                    target=_dispatch_langfuse_batch,
                    args=(batch, pub, sec, host),
                    daemon=True,
                ).start()
                summary["langfuse_dispatched"] = True
        return summary


def estimate_tokens(text: str) -> int:
    """Ước lượng số token: Tiếng Việt ~2.2 ký tự/token, Tiếng Anh ~4 ký tự/token"""
    if not text:
        return 0
    return max(1, int(len(text) / 2.8))


def calculate_cost(input_tokens: int, output_tokens: int, model_name: str = "gemini-3.5-flash") -> float:
    """Tính chi phí ước tính theo USD"""
    if (model_name or "").endswith(":free"):
        return 0.0
    pricing = GEMINI_PRICING.get(model_name, GEMINI_PRICING["gemini-3.5-flash"])
    input_cost = (input_tokens / 1_000_000) * pricing["input_per_m"]
    output_cost = (output_tokens / 1_000_000) * pricing["output_per_m"]
    return round(input_cost + output_cost, 6)


class TelemetryTracker:
    def __init__(self, max_records: int = 1000):
        self.max_records = max_records
        self.records: List[Dict[str, Any]] = []
        self.recent_traces: List[Dict[str, Any]] = []
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0
        self.total_requests = 0
        self._lock = threading.Lock()
        self._load()

    def _load(self):
        if TELEMETRY_FILE.exists():
            try:
                data = json.loads(TELEMETRY_FILE.read_text(encoding="utf-8"))
                self.records = data.get("records", [])
                self.recent_traces = data.get("recent_traces", [])[-50:]
                self.total_input_tokens = data.get("total_input_tokens", 0)
                self.total_output_tokens = data.get("total_output_tokens", 0)
                self.total_cost_usd = data.get("total_cost_usd", 0.0)
                self.total_requests = data.get("total_requests", 0)
            except Exception:
                pass

    def _save(self):
        try:
            TELEMETRY_FILE.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "total_cost_usd": round(self.total_cost_usd, 5),
                "total_requests": self.total_requests,
                "records": self.records[-self.max_records:],
                "recent_traces": self.recent_traces[-50:],
            }
            tmp_path = TELEMETRY_FILE.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp_path.replace(TELEMETRY_FILE)
        except Exception:
            pass

    def record_trace_summary(self, trace_summary: Dict[str, Any]) -> None:
        with self._lock:
            self.recent_traces.append(trace_summary)
            if len(self.recent_traces) > 50:
                self.recent_traces = self.recent_traces[-50:]

    def record_request(
        self,
        endpoint: str,
        model_name: str,
        input_text: str,
        output_text: str,
        latency_breakdown: Dict[str, float],
        is_cache_hit: bool = False,
        *,
        prompt_version: str = "v2.1",
        perspective_lens: str = "neutral",
        provider: Optional[str] = None,
        trace_id: Optional[str] = None,
    ):
        """Ghi nhận một lượt gọi AI kèm chi phí, phiên bản prompt, góc nhìn và thời gian trễ"""
        in_tokens = estimate_tokens(input_text)
        out_tokens = estimate_tokens(output_text)
        cost = 0.0 if is_cache_hit else calculate_cost(in_tokens, out_tokens, model_name)
        resolved_provider = provider or infer_provider(model_name)

        total_latency_ms = sum(latency_breakdown.values())

        entry = {
            "endpoint": endpoint,
            "model": model_name,
            "provider": resolved_provider,
            "prompt_version": prompt_version,
            "perspective_lens": perspective_lens,
            "trace_id": trace_id,
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "total_tokens": in_tokens + out_tokens,
            "cost_usd": cost,
            "is_cache_hit": is_cache_hit,
            "latency_ms": round(total_latency_ms, 2),
            "breakdown_ms": {k: round(v, 2) for k, v in latency_breakdown.items()},
            "timestamp": time.time(),
        }

        with self._lock:
            self.records.append(entry)
            self.total_input_tokens += in_tokens
            self.total_output_tokens += out_tokens
            self.total_cost_usd += cost
            self.total_requests += 1

            if len(self.records) > self.max_records:
                self.records = self.records[-self.max_records:]

            self._save()
        return entry

    def get_summary(self) -> Dict[str, Any]:
        """Tổng hợp các chỉ số p50, p95 latency, chi phí và trạng thái Langfuse"""
        with self._lock:
            latencies = sorted([r["latency_ms"] for r in self.records]) if self.records else [0.0]
            traces_count = len(self.recent_traces)
            rec_count = len(self.records)
            tot_req = self.total_requests
            tot_in = self.total_input_tokens
            tot_out = self.total_output_tokens
            tot_cost = self.total_cost_usd
        n = len(latencies)
        p50 = latencies[int(n * 0.50)] if n else 0.0
        p95 = latencies[min(int(n * 0.95), n - 1)] if n else 0.0

        return {
            "total_requests": tot_req,
            "total_input_tokens": tot_in,
            "total_output_tokens": tot_out,
            "total_tokens": tot_in + tot_out,
            "total_cost_usd": round(tot_cost, 4),
            "latency_p50_ms": round(p50, 1),
            "latency_p95_ms": round(p95, 1),
            "recent_requests_count": rec_count,
            "recent_traces_count": traces_count,
            "langfuse_enabled": is_langfuse_enabled(),
        }


# Singleton instance
_telemetry_instance = TelemetryTracker()


def get_telemetry() -> TelemetryTracker:
    return _telemetry_instance
