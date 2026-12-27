# src/analyzer.py
"""
SecureDoc AI — Legal Document Auditor & Conversational Orchestrator
Coordinates Document Ingestion, Legal RAG, Prompts, and Hybrid LLM Router.
"""
import re
import copy
import json
import time
import hashlib
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from typing import Callable
from dotenv import load_dotenv

from src.legal_kb import get_rag_engine
from src.legal_verifier import (
    classify_contract_document,
    extract_document_clauses,
    format_clause_checklist_for_prompt,
    retrieve_laws_multi_query,
    verify_and_reconcile_audit,
)
from src.prompts import PROMPT_VERSION, build_chat_prompt, build_audit_prompt
from src.guardrails import (
    GuardrailBlockedError,
    ThinkTagStreamFilter,
    check_layer2_ai_guardrail,
    clean_llm_output,
    expired_statute_callout,
    sanitize_untrusted_document,
)
from src.llm import check_ollama_status, call_with_fallback, stream_with_fallback
from src.schemas import (
    CitationRepairSchema,
    ContractAuditSchema,
    MissedClausesPatchSchema,
    RedTeamResponseSchema,
    validate_audit_payload,
)
from src.telemetry import AuditTraceContext, infer_provider

load_dotenv()

_AUDIT_RESULT_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_AUDIT_CACHE_LOCK = threading.Lock()
_AUDIT_CACHE_MAX = 128


def _audit_cache_key(
    cleaned_text: str,
    model_name: str,
    party_role: str,
    agent_instructions: str = "",
) -> str:
    digest = hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()
    agent_sig = hashlib.sha256(agent_instructions.encode("utf-8")).hexdigest()[:12] if agent_instructions.strip() else "none"
    return f"{PROMPT_VERSION}::{model_name}::{party_role}::{agent_sig}::{digest}"


def _build_chat_prompt(
    context: str,
    question: str,
    chat_history: list | None = None,
    party_role: str = "neutral",
    agent_instructions: str = "",
    *,
    run_layer2_guard: bool = False,
) -> str:
    """
    Xây dựng prompt chat tối ưu token & bảo mật 5 tầng:
    - Sanitize Indirect Prompt Injection trong nội dung tài liệu đính kèm.
    - Chạy SONG SONG Layer-2 AI Safety Guardrail (Cloudflare Llama Guard 3 8B / Gemini Judge) với Hybrid RAG + Cohere Rerank.
    """
    safe_context, _ = sanitize_untrusted_document(context) if (context and context.strip()) else ("", [])
    is_contract_doc = True
    if safe_context and safe_context.strip():
        is_contract_doc = classify_contract_document(safe_context)["is_contract"]

    legal_keywords = [
        "luật", "quy định", "phạt", "bồi thường", "chấm dứt", "hủy bỏ",
        "đặt cọc", "lãi suất", "nda", "bảo mật", "khoản", "điều",
        "lao động", "dữ liệu cá nhân", "hợp đồng", "tranh chấp",
    ]
    should_run_rag = is_contract_doc and any(k in question.lower() for k in legal_keywords)

    def _fetch_rag() -> str:
        if not should_run_rag:
            return ""
        try:
            rag_engine = get_rag_engine()
            matched_laws = rag_engine.retrieve_relevant_laws(question, top_k=5, rerank_mode="fast")
            if matched_laws:
                return f"\nCĂN CỨ PHÁP LUẬT LIÊN QUAN ĐƯỢC TRÍCH XUẤT TỪ VECTOR RAG:\n{rag_engine.format_laws_for_prompt(matched_laws)}\n"
        except Exception:
            pass
        return ""

    rag_section = ""
    if run_layer2_guard:
        if should_run_rag:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_guard = pool.submit(check_layer2_ai_guardrail, question)
                fut_rag = pool.submit(_fetch_rag)
                is_safe, guard_cat, guard_msg = fut_guard.result()
                if not is_safe:
                    raise GuardrailBlockedError(guard_cat, guard_msg)
                rag_section = fut_rag.result()
        else:
            is_safe, guard_cat, guard_msg = check_layer2_ai_guardrail(question)
            if not is_safe:
                raise GuardrailBlockedError(guard_cat, guard_msg)
    else:
        rag_section = _fetch_rag()

    return build_chat_prompt(
        safe_context,
        question,
        chat_history,
        rag_section=rag_section,
        party_role=party_role,
        is_contract_doc=is_contract_doc,
        agent_instructions=agent_instructions,
    )


def _build_rag_query_from_document(cleaned_text: str) -> str:
    """Lấy mẫu đại diện từ cả đầu, giữa và cuối hợp đồng dài để RAG không bỏ sót điều khoản phạt/tranh chấp."""
    if len(cleaned_text) <= 5500:
        return cleaned_text
    mid = len(cleaned_text) // 2
    return (
        cleaned_text[:2000]
        + "\n"
        + cleaned_text[mid - 750 : mid + 750]
        + "\n"
        + cleaned_text[-2000:]
    )


def _safe_parse_audit_json(response_text: str, *, enforce_audit_schema: bool = False) -> dict:
    """Parse JSON an toàn từ LLM: lọc <think>, sửa dấu phẩy thừa và chuẩn hóa qua Pydantic v2 Strict Schema."""
    raw = clean_llm_output(response_text or "")
    start, end = raw.find("{"), raw.rfind("}")
    candidate = raw[start : end + 1] if (start != -1 and end > start) else raw

    parsed: dict | None = None
    try:
        loaded = json.loads(candidate)
        if isinstance(loaded, dict):
            parsed = loaded
    except json.JSONDecodeError:
        repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            loaded = json.loads(repaired)
            if isinstance(loaded, dict):
                parsed = loaded
        except json.JSONDecodeError:
            parsed = None

    if parsed is not None:
        if enforce_audit_schema:
            try:
                return validate_audit_payload(parsed)
            except Exception as exc:
                logging.warning("⚠️ Pydantic schema coercion fallback (%s)", exc)
        return parsed

    logging.warning("⚠️ LLM trả về JSON không hợp lệ, kích hoạt cấu trúc fallback an toàn.")
    fallback_summary = raw[:600] if raw else "Không thể phân tích cấu trúc JSON từ mô hình AI. Vui lòng thử lại."
    return validate_audit_payload(
        {
            "risk_score": 50,
            "risk_level": "MEDIUM RISK",
            "risk_counts": {"high": 0, "medium": 1, "low": 0},
            "clauses_reviewed": 0,
            "executive_summary": fallback_summary,
            "recommendation": "Vui lòng kiểm tra thủ công hoặc chạy thẩm định lại bằng model dự phòng.",
            "clauses": [],
        }
    )


def _call_structured_json(prompt: str, *, model_name: str, byok: dict | None = None, schema=None) -> str:
    """Gọi LLM ở chế độ JSON kèm Pydantic v2 response_schema (an toàn với cả mock test không nhận response_schema)."""
    extra_kw: dict = {"byok": byok} if byok else {}
    if schema is not None and not byok:
        try:
            return call_with_fallback(
                prompt,
                primary_model=model_name,
                json_mode=True,
                response_schema=schema,
                **extra_kw,
            )
        except TypeError:
            pass
    return call_with_fallback(prompt, primary_model=model_name, json_mode=True, **extra_kw)


def _audit_missed_clauses_patch(
    missed_clause_objs: list[dict],
    legal_grounding_text: str,
    model_name: str,
    byok: dict | None = None,
) -> list[dict]:
    """
    Self-Healing Pass (chỉ kích hoạt khi phát hiện bỏ sót Điều khoản ở lượt 1):
    Gửi riêng đúng nội dung các Điều khoản bị sót để bổ sung vào bảng kết quả, đảm bảo độ phủ 100%.
    """
    if not missed_clause_objs:
        return []

    snippets = "\n\n".join(
        f"[{c['ref']}{(': ' + c['title']) if c.get('title') else ''}]\n{c.get('body', '')[:1500]}"
        for c in missed_clause_objs[:8]
    )
    patch_prompt = f"""
    Bạn là Chuyên gia Kiểm định Pháp lý (Self-Correction Critic Agent).
    Lượt thẩm định trước đã bỏ sót các điều khoản dưới đây trong hợp đồng. Hãy đánh giá bổ sung ĐÚNG các điều khoản này và đối chiếu với kho luật RAG bên dưới:

    CÁC ĐIỀU KHOẢN BỊ SÓT:
    --------------------------------------------------
    {snippets}
    --------------------------------------------------

    GROUND TRUTH LAW (RAG):
    {legal_grounding_text}

    BẮT BUỘC TRẢ VỀ DUY NHẤT 1 ĐỐI TƯỢNG JSON HỢP LỆ:
    {{
      "clauses": [
        {{
          "ref": "<Đúng tên Điều X gốc>",
          "topic": "<Chủ đề ngắn gọn của điều khoản>",
          "status": "<Cao / Trung bình / Thấp>",
          "action": "<Đề xuất sửa / Cần xem xét / Chấp nhận>",
          "note": "<Giải thích rủi ro ngắn gọn, trích đúng Điều luật RAG nếu có>"
        }}
      ]
    }}
    """
    try:
        patch_raw = _call_structured_json(
            patch_prompt, model_name=model_name, byok=byok, schema=MissedClausesPatchSchema
        )
        parsed = _safe_parse_audit_json(patch_raw)
        extra = parsed.get("clauses")
        return extra if isinstance(extra, list) else []
    except Exception as e:
        logging.warning(f"⚠️ Self-Healing Pass bỏ qua do lỗi nhẹ: {e}")
        return []


def _heal_ungrounded_citations_patch(
    audit_data: dict,
    ungrounded_articles: list[str],
    legal_grounding_text: str,
    model_name: str,
    byok: dict | None = None,
) -> dict | None:
    """
    Citation Grounding Self-Healing Pass (chỉ kích hoạt khi Critic phát hiện trích dẫn ngoài kho RAG
    hoặc viện dẫn văn bản hết hiệu lực như Nghị định 13/2023/NĐ-CP):
    Gửi đúng các mục bị dính trích dẫn chưa kiểm chứng để viết lại bám sát 100% Ground-Truth MOJ RAG.
    """
    if not ungrounded_articles or not isinstance(audit_data, dict):
        return None
    compact_clauses = [
        {"ref": c.get("ref", ""), "note": c.get("note", "")}
        for c in (audit_data.get("clauses") or [])
        if isinstance(c, dict)
    ]
    repair_prompt = f"""
    Bạn là Chuyên gia Kiểm định Trích dẫn Pháp lý (Citation Grounding Critic Agent).
    Báo cáo thẩm định trước chứa các trích dẫn pháp lý KHÔNG CÓ TRONG KHO LUẬT MOJ HIỆN HÀNH hoặc ĐÃ HẾT HIỆU LỰC:
    {json.dumps(ungrounded_articles, ensure_ascii=False)}

    CHỈ ĐƯỢC PHÉP trích dẫn đúng các Điều luật và tên Luật có mặt trong GROUND TRUTH LAW (MOJ vbpl.vn) dưới đây:
    --------------------------------------------------
    {legal_grounding_text}
    --------------------------------------------------

    DỮ LIỆU CẦN HIỆU ĐÍNH (giữ nguyên nhận định rủi ro và số Điều hợp đồng, CHỈ sửa/gỡ các trích dẫn điều luật ngoài kho RAG hoặc văn bản hết hiệu lực như Nghị định 13/2023/NĐ-CP):
    - executive_summary: {json.dumps(audit_data.get("executive_summary", ""), ensure_ascii=False)}
    - recommendation: {json.dumps(audit_data.get("recommendation", ""), ensure_ascii=False)}
    - clauses: {json.dumps(compact_clauses, ensure_ascii=False)}

    BẮT BUỘC TRẢ VỀ DUY NHẤT 1 JSON HỢP LỆ:
    {{
      "executive_summary": "<Đã hiệu đính trích dẫn chuẩn MOJ RAG>",
      "recommendation": "<Đã hiệu đính trích dẫn chuẩn MOJ RAG>",
      "clauses": [
        {{"ref": "<Giữ đúng ref gốc>", "note": "<Đã hiệu đính, chỉ viện dẫn Điều luật có trong GROUND TRUTH LAW hoặc giải thích rủi ro thương mại không bịa số điều>"}}
      ]
    }}
    """
    try:
        raw = _call_structured_json(
            repair_prompt, model_name=model_name, byok=byok, schema=CitationRepairSchema
        )
        repaired = _safe_parse_audit_json(raw)
        if not isinstance(repaired, dict) or not repaired.get("executive_summary"):
            return None
        return repaired
    except Exception as e:
        logging.warning(f"⚠️ Citation Self-Healing Pass bỏ qua do lỗi nhẹ: {e}")
        return None


def audit_document(
    cleaned_text: str,
    model_name: str = "gemini-3.5-flash-lite",
    party_role: str = "neutral",
    trace: AuditTraceContext | None = None,
    on_stage: Callable[[str, dict], None] | None = None,
    byok: dict | None = None,
    agent_instructions: str = "",
) -> dict:
    """
    Pipeline thẩm định song song tốc độ cao & chống ảo giác (kèm Langfuse/Observability Span Tracing):
    1. Exact SHA-256 Audit Cache (<15ms nếu tái thẩm định cùng văn bản + góc nhìn).
    2. Clause Extractor Agent (0-token) + Batch Multi-Query RAG (1 request duy nhất).
    3. Song song hóa Auditor LLM & Devil's Advocate Red-Team Agent (giảm ~50% thời gian chờ LLM).
    4. Verification Critic Agent & Conditional Self-Healing.
    """
    def _emit(stage: str, info: dict | None = None):
        if on_stage is not None:
            try:
                on_stage(stage, info or {})
            except Exception:
                pass

    own_trace = trace is None
    if own_trace:
        trace = AuditTraceContext(
            "contract_audit",
            prompt_version=PROMPT_VERSION,
            perspective_lens=party_role,
            model_name=model_name,
            cache_hit=False,
        )

    effective_model_key = f"byok:{byok.get('provider')}:{byok.get('model_id')}" if (byok and byok.get("api_key")) else model_name
    cache_key = _audit_cache_key(cleaned_text, effective_model_key, party_role, agent_instructions=agent_instructions)
    with _AUDIT_CACHE_LOCK:
        cached_audit = _AUDIT_RESULT_CACHE.get(cache_key)
        if cached_audit is not None:
            _AUDIT_RESULT_CACHE.move_to_end(cache_key)
            cached_copy = copy.deepcopy(cached_audit)
            trace.cache_hit = True
            trace.add_span("Document Audit Cache", duration_ms=0.5, metadata={"hit": True})
            cached_copy["trace_id"] = trace.trace_id
            cached_copy["cache_hit"] = True
            _emit("cache_hit", {"risk_score": cached_copy.get("risk_score")})
            if own_trace:
                trace.finish(metadata={"risk_score": cached_copy.get("risk_score"), "cache_hit": True})
            return cached_copy

    rag_engine = get_rag_engine()

    # Giai đoạn 0 (Layer-1b Security): Quét & vô hiệu hóa Indirect Prompt Injection nhúng ẩn trong file hợp đồng
    t_san = time.perf_counter()
    cleaned_text, doc_injection_alerts = sanitize_untrusted_document(cleaned_text)
    trace.add_span(
        "Doc Indirect-Injection Sanitizer",
        duration_ms=(time.perf_counter() - t_san) * 1000.0,
        metadata={"alerts_count": len(doc_injection_alerts)},
    )

    # Giai đoạn 1: Bóc tách cấu trúc Điều khoản gốc
    t0 = time.perf_counter()
    extracted_clauses = extract_document_clauses(cleaned_text)
    clause_checklist = format_clause_checklist_for_prompt(extracted_clauses)
    trace.add_span(
        "Clause Extractor",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        metadata={"extracted_clauses_count": len(extracted_clauses)},
    )
    _emit("clauses", {"clauses_detected": len(extracted_clauses)})

    # Giai đoạn 2: Batch Multi-Query Legal RAG (1 HTTP call duy nhất)
    t_rag = time.perf_counter()
    relevant_laws = retrieve_laws_multi_query(rag_engine, cleaned_text, extracted_clauses, max_laws=6)
    legal_grounding_text = rag_engine.format_laws_for_prompt(relevant_laws)
    trace.add_span(
        "Hybrid RAG + Rerank",
        duration_ms=(time.perf_counter() - t_rag) * 1000.0,
        input_preview=cleaned_text[:300],
        output_preview=", ".join(f"{x.get('law_name')} {x.get('article')}" for x in relevant_laws),
        metadata={"retrieved_laws_count": len(relevant_laws)},
    )
    _emit(
        "rag",
        {
            "laws_count": len(relevant_laws),
            "laws": [f"{x.get('law_name', '')} ({x.get('article', '')})" for x in relevant_laws[:3]],
        },
    )

    # Giai đoạn 3: Chạy SONG SONG Auditor LLM + Devil's Advocate Red-Team + Contradiction Detector
    prompt = build_audit_prompt(
        cleaned_text,
        legal_grounding_text,
        clause_checklist=clause_checklist,
        party_role=party_role,
        agent_instructions=agent_instructions,
    )
    red_team_prompt = f"""
Bạn là luật sư của BÊN ĐỐI PHƯƠNG trong một buổi red-team nội bộ. Hãy tìm tối đa 5 lỗ hổng thực tế trong dự thảo dưới đây có thể bị lợi dụng để trì hoãn thanh toán, né phạt hoặc gây tranh chấp. Chỉ dựa vào nội dung văn bản và ground truth được cung cấp; không khẳng định kết quả kiện tụng.
DỰ THẢO: {cleaned_text[:18000]}
CĂN CỨ RAG: {legal_grounding_text[:8000]}
Trả về JSON duy nhất: {{"findings":[{{"issue":"...","counterparty_argument":"...","clause_ref":"...","proposed_guardrail":"...","severity":"high|medium|low"}}]}}
"""

    _emit("llm", {"model": model_name, "clauses_detected": len(extracted_clauses)})

    def _run_primary_audit() -> tuple[str, float]:
        ts = time.perf_counter()
        txt = _call_structured_json(prompt, model_name=model_name, byok=byok, schema=ContractAuditSchema)
        return txt, (time.perf_counter() - ts) * 1000.0

    def _run_red_team() -> tuple[str | None, float, Exception | None]:
        ts = time.perf_counter()
        try:
            txt = _call_structured_json(red_team_prompt, model_name=model_name, byok=byok, schema=RedTeamResponseSchema)
            return txt, (time.perf_counter() - ts) * 1000.0, None
        except Exception as err:
            return None, (time.perf_counter() - ts) * 1000.0, err

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_audit = pool.submit(_run_primary_audit)
        fut_rt = pool.submit(_run_red_team)

        t_contra = time.perf_counter()
        from src.contradictions import detect_internal_contradictions
        internal_contradictions = detect_internal_contradictions(cleaned_text)
        contra_ms = (time.perf_counter() - t_contra) * 1000.0

        response_text, aud_ms = fut_audit.result()
        rt_raw, rt_ms, rt_err = fut_rt.result()

    data = _safe_parse_audit_json(response_text, enforce_audit_schema=True)
    trace.add_span(
        "Auditor LLM",
        kind="GENERATION",
        model=model_name,
        duration_ms=aud_ms,
        input_preview=prompt[:350],
        output_preview=response_text[:350],
        metadata={"prompt_version": PROMPT_VERSION, "party_role": party_role},
    )
    data["internal_contradictions"] = internal_contradictions
    data["document_injection_alerts"] = doc_injection_alerts
    trace.add_span(
        "Contradiction Detector",
        duration_ms=contra_ms,
        metadata={"contradictions_count": len(internal_contradictions)},
    )
    data["party_role"] = party_role
    data["prompt_version"] = PROMPT_VERSION
    data["provider"] = infer_provider(model_name)
    data["model_used"] = model_name

    if rt_err is None and rt_raw is not None:
        red_team = _safe_parse_audit_json(rt_raw)
        data["devils_advocate"] = red_team.get("findings", [])[:5]
        trace.add_span(
            "Red-Team Agent",
            kind="GENERATION",
            model=model_name,
            duration_ms=rt_ms,
            output_preview=rt_raw[:350],
            metadata={"findings_count": len(data["devils_advocate"])},
        )
    else:
        logging.warning("Devil's Advocate pass không khả dụng: %s", rt_err)
        data["devils_advocate"] = []
        trace.add_span(
            "Red-Team Agent",
            kind="GENERATION",
            model=model_name,
            duration_ms=rt_ms,
            metadata={"error": str(rt_err)},
        )

    data["retrieved_laws"] = [
        {
            "law_name": item.get("law_name"),
            "article": item.get("article"),
            "title": item.get("title"),
            "relevance_score": item.get("relevance_score"),
        }
        for item in relevant_laws
    ]

    # Giai đoạn 4: Critic Verification Agent (0-token kiểm định trích dẫn & độ phủ điều khoản)
    t_ver = time.perf_counter()
    data = verify_and_reconcile_audit(data, cleaned_text, extracted_clauses, relevant_laws)

    # Giai đoạn 5 (Conditional Self-Healing): Chỉ gọi bổ sung nếu phát hiện sót Điều khoản thật sự
    verif = data.get("verification") or {}
    missed_labels = verif.get("missed_clauses") or []
    if len(extracted_clauses) >= 2 and missed_labels:
        missed_set = {lbl.split(":")[0].strip().lower() for lbl in missed_labels}
        missed_objs = [c for c in extracted_clauses if c["ref"].lower() in missed_set]
        if missed_objs:
            logging.info(f"🔄 Self-Healing Agent phát hiện sót {len(missed_objs)} điều khoản, đang rà bổ sung...")
            t_sh = time.perf_counter()
            patched_clauses = _audit_missed_clauses_patch(missed_objs, legal_grounding_text, model_name=model_name, byok=byok)
            trace.add_span(
                "Self-Healing Critic",
                kind="GENERATION",
                model=model_name,
                duration_ms=(time.perf_counter() - t_sh) * 1000.0,
                metadata={"missed_count": len(missed_objs), "healed_count": len(patched_clauses)},
            )
            if patched_clauses:
                data.setdefault("clauses", []).extend(patched_clauses)
                data = verify_and_reconcile_audit(data, cleaned_text, extracted_clauses, relevant_laws)
                data["verification"]["self_healed_clauses"] = len(patched_clauses)

    # Giai đoạn 5b (Conditional Citation Self-Healing): Chỉ kích hoạt nếu còn trích dẫn ngoài kho MOJ RAG hoặc văn bản hết hiệu lực
    verif = data.get("verification") or {}
    ungrounded_list = verif.get("ungrounded_law_articles") or []
    if ungrounded_list and relevant_laws:
        logging.info(f"🛡️ Citation Self-Healing Agent phát hiện {len(ungrounded_list)} trích dẫn chưa kiểm chứng ({ungrounded_list}), đang hiệu đính...")
        t_csh = time.perf_counter()
        repaired = _heal_ungrounded_citations_patch(
            data, ungrounded_list, legal_grounding_text, model_name=model_name, byok=byok
        )
        trace.add_span(
            "Citation Self-Healing Critic",
            kind="GENERATION",
            model=model_name,
            duration_ms=(time.perf_counter() - t_csh) * 1000.0,
            metadata={"ungrounded_before": len(ungrounded_list), "repaired": bool(repaired)},
        )
        if repaired:
            if repaired.get("executive_summary"):
                data["executive_summary"] = repaired["executive_summary"]
            if repaired.get("recommendation"):
                data["recommendation"] = repaired["recommendation"]
            repaired_notes = {
                str(c.get("ref", "")).strip().lower(): c.get("note", "")
                for c in (repaired.get("clauses") or [])
                if isinstance(c, dict) and c.get("ref") and c.get("note")
            }
            for cl in (data.get("clauses") or []):
                if isinstance(cl, dict):
                    k_ref = str(cl.get("ref", "")).strip().lower()
                    if k_ref in repaired_notes:
                        cl["note"] = repaired_notes[k_ref]
            data = verify_and_reconcile_audit(data, cleaned_text, extracted_clauses, relevant_laws)
            data["verification"]["self_healed_citations"] = len(ungrounded_list)

    trace.add_span(
        "Citation Verifier",
        duration_ms=(time.perf_counter() - t_ver) * 1000.0,
        metadata={
            "coverage_pct": (data.get("verification") or {}).get("coverage_pct"),
            "quote_verified": (data.get("verification") or {}).get("quote_verified"),
        },
    )
    data["trace_id"] = trace.trace_id
    if data.get("clauses"):
        with _AUDIT_CACHE_LOCK:
            _AUDIT_RESULT_CACHE[cache_key] = copy.deepcopy(data)
            while len(_AUDIT_RESULT_CACHE) > _AUDIT_CACHE_MAX:
                _AUDIT_RESULT_CACHE.popitem(last=False)
    _emit("verified", {"risk_score": data.get("risk_score"), "clauses_reviewed": data.get("clauses_reviewed")})
    if own_trace:
        trace.finish(metadata={"risk_score": data.get("risk_score")})

    return data


def chat_followup_stream(
    context: str,
    question: str,
    chat_history: list | None = None,
    model_name: str = "gemini-3.5-flash-lite",
    party_role: str = "neutral",
    byok: dict | None = None,
    agent_instructions: str = "",
):
    """
    Generator trả về từng mảnh chữ (Token Streaming) theo thời gian thực:
    - Lọc sạch thẻ <think>/<script> ngay lúc stream (Stateful ThinkTagStreamFilter) đảm bảo TTFT nhanh nhất.
    - Hậu kiểm điều luật hết hiệu lực (VD: NĐ 13/2023/NĐ-CP -> Luật DLCN 91/2025/QH15) ở cuối phản hồi.
    """
    prompt = _build_chat_prompt(
        context,
        question,
        chat_history,
        party_role=party_role,
        agent_instructions=agent_instructions,
        run_layer2_guard=True,
    )
    extra_kw = {"byok": byok} if byok else {}
    stream_filter = ThinkTagStreamFilter()
    accumulated: list[str] = []

    for raw_chunk in stream_with_fallback(prompt, primary_model=model_name, **extra_kw):
        safe_piece = stream_filter.feed(raw_chunk)
        if safe_piece:
            accumulated.append(safe_piece)
            yield safe_piece

    tail = stream_filter.flush()
    if tail:
        accumulated.append(tail)
        yield tail

    callout = expired_statute_callout("".join(accumulated))
    if callout:
        yield callout
