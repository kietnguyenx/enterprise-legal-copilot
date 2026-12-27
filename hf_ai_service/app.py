"""
SecureDoc AI — Vietnamese NLP Microservice for Hugging Face Spaces (Docker SDK, Port 7860)
Provides:
  - GET  /health : Public liveness & model-load readiness check
  - POST /rerank : Vietnamese Cross-Encoder reranking (default: AITeamVN/Vietnamese_Reranker)
  - POST /ner    : Vietnamese PII Named Entity Recognition (default: NlpHUST/ner-vietnamese-electra-base)
"""

import hmac
import logging
import math
import numbers
import os
import threading
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger("securedoc.hf_ai_service")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())

DEFAULT_RERANKER_MODEL = "AITeamVN/Vietnamese_Reranker"
DEFAULT_NER_MODEL = "NlpHUST/ner-vietnamese-electra-base"

MAX_RERANK_DOCUMENTS = 50
MAX_RERANK_QUERY_CHARS = 4_000
MAX_RERANK_DOC_CHARS = 4_000
MAX_NER_TEXT_CHARS = 20_000
NER_CHUNK_CHARS = 1_200

_reranker_lock = threading.Lock()
_ner_lock = threading.Lock()
_reranker: Any = None
_ner_pipeline: Any = None
_loaded_reranker_model: str | None = None
_loaded_ner_model: str | None = None

_ENTITY_LABEL_MAP: dict[str, Literal["PERSON", "ORG", "LOC", "MISC"]] = {
    "PER": "PERSON",
    "PERSON": "PERSON",
    "NAME": "PERSON",
    "FULL_NAME": "PERSON",
    "PATIENT": "PERSON",
    "DOCTOR": "PERSON",
    "ORG": "ORG",
    "ORGANIZATION": "ORG",
    "ORGANISATION": "ORG",
    "COMPANY": "ORG",
    "CORP": "ORG",
    "LOC": "LOC",
    "LOCATION": "LOC",
    "ADDRESS": "LOC",
    "ADDR": "LOC",
    "GPE": "LOC",
    "FAC": "LOC",
    "MISC": "MISC",
    "MISCELLANEOUS": "MISC",
}


def get_reranker_model_name() -> str:
    return os.getenv("RERANKER_MODEL", DEFAULT_RERANKER_MODEL).strip() or DEFAULT_RERANKER_MODEL


def get_ner_model_name() -> str:
    return os.getenv("NER_MODEL", DEFAULT_NER_MODEL).strip() or DEFAULT_NER_MODEL


def _is_truthy(val: str | None) -> bool:
    return (val or "").strip().lower() in {"1", "true", "yes", "on"}


def _verify_bearer_token(authorization: str | None = Header(default=None)) -> None:
    """Enforce optional Bearer auth when HF_SPACE_API_TOKEN is configured."""
    expected = os.getenv("HF_SPACE_API_TOKEN", "").strip()
    if not expected:
        return
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format. Expected 'Bearer <token>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    provided = parts[1].strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


class _TransformersRerankerAdapter:
    """Fallback Cross-Encoder adapter using raw transformers AutoModelForSequenceClassification."""

    def __init__(self, model_name: str, max_length: int = 512) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self._max_length = max_length
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self._model.eval()

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        queries = [p[0] for p in pairs]
        docs = [p[1] for p in pairs]
        encoded = self._tokenizer(
            queries,
            docs,
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        with self._torch.no_grad():
            logits = self._model(**encoded).logits
            if logits.ndim == 2 and logits.shape[-1] == 1:
                probs = self._torch.sigmoid(logits.squeeze(-1))
            elif logits.ndim == 2 and logits.shape[-1] >= 2:
                probs = self._torch.softmax(logits, dim=-1)[:, -1]
            else:
                probs = self._torch.sigmoid(logits.reshape(-1))
        return [float(v) for v in probs.detach().cpu().tolist()]


def _load_reranker(model_name: str) -> Any:
    max_len = int(os.getenv("RERANKER_MAX_LENGTH", "512") or "512")
    try:
        from sentence_transformers import CrossEncoder

        logger.info("Loading CrossEncoder reranker: %s", model_name)
        return CrossEncoder(model_name, max_length=max_len, device="cpu")
    except Exception as exc:
        logger.warning(
            "CrossEncoder load failed for %s (%s); falling back to AutoModelForSequenceClassification.",
            model_name,
            exc,
        )
        return _TransformersRerankerAdapter(model_name, max_length=max_len)


def _get_reranker() -> tuple[Any, str]:
    global _reranker, _loaded_reranker_model
    model_name = get_reranker_model_name()
    if _reranker is not None and (_loaded_reranker_model is None or _loaded_reranker_model == model_name):
        return _reranker, model_name
    with _reranker_lock:
        if _reranker is None or (_loaded_reranker_model is not None and _loaded_reranker_model != model_name):
            _reranker = _load_reranker(model_name)
            _loaded_reranker_model = model_name
        return _reranker, model_name


def _load_ner_pipeline(model_name: str) -> Any:
    from transformers import pipeline

    logger.info("Loading Vietnamese NER pipeline: %s", model_name)
    return pipeline(
        "token-classification",
        model=model_name,
        tokenizer=model_name,
        aggregation_strategy="simple",
        device=-1,
    )


def _get_ner_pipeline() -> tuple[Any, str]:
    global _ner_pipeline, _loaded_ner_model
    model_name = get_ner_model_name()
    if _ner_pipeline is not None and (_loaded_ner_model is None or _loaded_ner_model == model_name):
        return _ner_pipeline, model_name
    with _ner_lock:
        if _ner_pipeline is None or (_loaded_ner_model is not None and _loaded_ner_model != model_name):
            _ner_pipeline = _load_ner_pipeline(model_name)
            _loaded_ner_model = model_name
        return _ner_pipeline, model_name


def _normalize_scores(raw_scores: Any, expected_len: int) -> list[float]:
    """Normalize reranker outputs (list/ndarray/tensor/scalar) into a 1-to-1 list of finite floats."""
    if expected_len == 0:
        return []
    if hasattr(raw_scores, "detach"):
        raw_scores = raw_scores.detach().cpu().tolist()
    elif hasattr(raw_scores, "tolist"):
        raw_scores = raw_scores.tolist()

    if isinstance(raw_scores, (int, float)):
        values = [raw_scores]
    else:
        values = list(raw_scores)

    normalized: list[float] = []
    for item in values:
        if isinstance(item, (list, tuple)):
            val = float(item[-1]) if item else 0.0
        else:
            val = float(item)
        if not math.isfinite(val):
            val = 0.0
        normalized.append(val)

    if len(normalized) != expected_len:
        raise RuntimeError(
            f"Reranker returned {len(normalized)} scores for {expected_len} documents."
        )
    return normalized


def _normalize_entity_label(raw_label: str | None) -> Literal["PERSON", "ORG", "LOC", "MISC"]:
    label = (raw_label or "").strip().upper()
    for prefix in ("B-", "I-", "E-", "S-", "U-", "B_", "I_", "E_", "S_", "U_"):
        if label.startswith(prefix):
            label = label[len(prefix) :]
            break
    return _ENTITY_LABEL_MAP.get(label, "MISC")


def _as_valid_offset(value: Any) -> int | None:
    """Convert Python int or numpy/Integral offsets cleanly while rejecting bool."""
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return int(value)
    return None


def _split_text_chunks(text: str, max_chars: int = NER_CHUNK_CHARS) -> list[tuple[int, str]]:
    """Split long Vietnamese legal text cleanly on paragraph/whitespace boundaries with exact offsets."""
    if len(text) <= max_chars:
        return [(0, text)]

    chunks: list[tuple[int, str]] = []
    n = len(text)
    pos = 0
    while pos < n:
        end = min(n, pos + max_chars)
        if end < n:
            split_at = text.rfind("\n", pos + max_chars // 2, end)
            if split_at == -1:
                split_at = text.rfind(" ", pos + max_chars // 2, end)
            if split_at > pos:
                end = split_at + 1
        chunks.append((pos, text[pos:end]))
        pos = end
    return chunks


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if _is_truthy(os.getenv("PRELOAD_MODELS", "false")):
        logger.info("PRELOAD_MODELS=true: preloading reranker and NER models...")
        try:
            _get_reranker()
        except Exception as exc:
            logger.error("Failed to preload reranker model: %s", exc)
        try:
            _get_ner_pipeline()
        except Exception as exc:
            logger.error("Failed to preload NER model: %s", exc)
    yield


app = FastAPI(
    title="SecureDoc AI Vietnamese NLP Service",
    description="Lightweight Hugging Face Spaces microservice for Vietnamese Legal Cross-Encoder Reranking and PII NER.",
    version="1.0.0",
    lifespan=lifespan,
)


class HealthResponse(BaseModel):
    status: str
    reranker_model: str
    ner_model: str
    reranker_loaded: bool
    ner_loaded: bool


class RerankRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=MAX_RERANK_QUERY_CHARS)
    documents: list[str] = Field(..., max_length=MAX_RERANK_DOCUMENTS)
    top_n: int | None = Field(default=None, ge=1, le=MAX_RERANK_DOCUMENTS)

    @field_validator("query")
    @classmethod
    def _validate_non_blank_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty or whitespace.")
        return cleaned


class RerankResponse(BaseModel):
    model: str
    scores: list[float]
    ranked_indices: list[int]


class NERRequest(BaseModel):
    text: str = Field(..., max_length=MAX_NER_TEXT_CHARS)
    min_score: float = Field(default=0.75, ge=0.0, le=1.0)


class NEREntity(BaseModel):
    entity: Literal["PERSON", "ORG", "LOC", "MISC"]
    text: str
    start: int
    end: int
    score: float


class NERResponse(BaseModel):
    model: str
    entities: list[NEREntity]


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "SecureDoc AI Vietnamese NLP Service",
        "endpoints": ["GET /health", "POST /rerank", "POST /ner"],
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        reranker_model=get_reranker_model_name(),
        ner_model=get_ner_model_name(),
        reranker_loaded=_reranker is not None,
        ner_loaded=_ner_pipeline is not None,
    )


@app.post("/rerank", response_model=RerankResponse, dependencies=[Depends(_verify_bearer_token)])
def rerank(req: RerankRequest) -> RerankResponse:
    model_name = get_reranker_model_name()
    if not req.documents:
        return RerankResponse(model=model_name, scores=[], ranked_indices=[])

    reranker, active_model = _get_reranker()
    pairs = [(req.query, (doc or "")[:MAX_RERANK_DOC_CHARS]) for doc in req.documents]

    try:
        raw_scores = reranker.predict(pairs)
        scores = _normalize_scores(raw_scores, expected_len=len(req.documents))
    except Exception as exc:
        logger.exception("Reranker inference failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Reranker inference failed: {exc}",
        ) from exc

    ranked_indices = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)
    if req.top_n is not None:
        ranked_indices = ranked_indices[: req.top_n]

    return RerankResponse(
        model=active_model,
        scores=scores,
        ranked_indices=ranked_indices,
    )


@app.post("/ner", response_model=NERResponse, dependencies=[Depends(_verify_bearer_token)])
def ner(req: NERRequest) -> NERResponse:
    model_name = get_ner_model_name()
    if not req.text or not req.text.strip():
        return NERResponse(model=model_name, entities=[])

    ner_pipe, active_model = _get_ner_pipeline()
    entities: list[NEREntity] = []
    seen_spans: set[tuple[str, int, int]] = set()

    try:
        for offset, chunk in _split_text_chunks(req.text, max_chars=NER_CHUNK_CHARS):
            if not chunk.strip():
                continue
            raw_items = ner_pipe(chunk) or []
            chunk_cursor = 0
            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                score = float(item.get("score", 0.0))
                if not math.isfinite(score) or score < req.min_score:
                    continue

                raw_label = item.get("entity_group") or item.get("entity") or item.get("label")
                norm_label = _normalize_entity_label(raw_label)

                start_idx = _as_valid_offset(item.get("start"))
                end_idx = _as_valid_offset(item.get("end"))
                if (
                    start_idx is not None
                    and end_idx is not None
                    and 0 <= start_idx < end_idx <= len(chunk)
                ):
                    abs_start = offset + start_idx
                    abs_end = offset + end_idx
                    span_text = req.text[abs_start:abs_end]
                    lead = len(span_text) - len(span_text.lstrip())
                    trail = len(span_text) - len(span_text.rstrip())
                    abs_start += lead
                    abs_end -= trail
                    span_text = span_text.strip()
                    chunk_cursor = max(chunk_cursor, end_idx)
                else:
                    candidate_text = str(item.get("word") or item.get("text") or "").strip()
                    if not candidate_text:
                        continue
                    found = chunk.find(candidate_text, chunk_cursor)
                    if found == -1:
                        found = chunk.find(candidate_text)
                    if found == -1:
                        continue
                    abs_start = offset + found
                    abs_end = abs_start + len(candidate_text)
                    span_text = req.text[abs_start:abs_end]
                    chunk_cursor = max(chunk_cursor, found + len(candidate_text))

                if not span_text or abs_end <= abs_start:
                    continue

                span_key = (norm_label, abs_start, abs_end)
                if span_key in seen_spans:
                    continue
                seen_spans.add(span_key)
                entities.append(
                    NEREntity(
                        entity=norm_label,
                        text=span_text,
                        start=abs_start,
                        end=abs_end,
                        score=round(score, 6),
                    )
                )
    except Exception as exc:
        logger.exception("NER inference failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"NER inference failed: {exc}",
        ) from exc

    entities.sort(key=lambda e: (e.start, e.end))
    return NERResponse(model=active_model, entities=entities)
