"""
SecureDoc AI — Pydantic v2 Strict Structured Output Schemas
Provides deterministic JSON Schema contracts for:
  - Gemini Structured Outputs (`response_schema=...`)
  - Multi-provider post-parse validation, type coercion, and safe defaults
    so malformed LLM JSON can never crash the UI canvas, verifier, or exporters.
"""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


class RiskCountsSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    high: int = Field(default=0, ge=0)
    medium: int = Field(default=0, ge=0)
    low: int = Field(default=0, ge=0)

    @field_validator("high", "medium", "low", mode="before")
    @classmethod
    def _coerce_non_neg_int(cls, v: Any) -> int:
        try:
            return max(0, int(float(v)))
        except (TypeError, ValueError):
            return 0


class NegotiationScenarioItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str = ""
    strategy: str = ""


class NegotiationScenariosSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    aggressive: NegotiationScenarioItem = Field(
        default_factory=lambda: NegotiationScenarioItem(
            title="Kịch bản Cứng rắn (Thế Áp Đảo)",
            strategy="Yêu cầu rà soát và điều chỉnh toàn bộ điều khoản bất lợi.",
        )
    )
    balanced: NegotiationScenarioItem = Field(
        default_factory=lambda: NegotiationScenarioItem(
            title="Kịch bản Cân bằng (Win - Win)",
            strategy="Thương lượng điều chỉnh về đúng trần quy định pháp luật Việt Nam hiện hành.",
        )
    )
    conservative: NegotiationScenarioItem = Field(
        default_factory=lambda: NegotiationScenarioItem(
            title="Kịch bản Dự phòng (Thế Yếu)",
            strategy="Bổ sung trần giới hạn trách nhiệm bồi thường và thời hạn khắc phục vi phạm.",
        )
    )


class TimelineMilestone(BaseModel):
    model_config = ConfigDict(extra="ignore")

    event: str = ""
    deadline: str = ""


class FaqItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    question: str = ""
    answer: str = ""


class NotebookLMStudioSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    executive_briefing: list[str] = Field(default_factory=list)
    timeline_milestones: list[TimelineMilestone] = Field(default_factory=list)
    suggested_faq: list[FaqItem] = Field(default_factory=list)
    missing_clauses: list[str] = Field(default_factory=list)


class AuditClauseItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ref: str = Field(default="", description="Tên điều khoản gốc, ví dụ: Điều 3")
    topic: str = Field(default="", description="Chủ đề ngắn gọn của điều khoản")
    status: str = Field(default="Trung bình", description="Cao / Trung bình / Thấp")
    action: str = Field(default="Cần xem xét", description="Đề xuất sửa / Cần xem xét / Chấp nhận")
    note: str = Field(default="", description="Giải thích rủi ro ngắn gọn, dẫn chiếu luật RAG nếu có")


class RedlineDiffSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    clause_title: str = "Legal Redline Diff"
    original: str = ""
    revised: str = ""


class ContractAuditSchema(BaseModel):
    """Canonical Pydantic v2 schema for contract risk audits."""

    model_config = ConfigDict(extra="ignore")

    risk_score: int = Field(default=50, ge=0, le=100)
    risk_level: Literal["HIGH RISK", "MEDIUM RISK", "LOW RISK"] = "MEDIUM RISK"
    executive_summary: str = ""
    recommendation: str = ""
    risk_counts: RiskCountsSchema = Field(default_factory=RiskCountsSchema)
    clauses_reviewed: int = Field(default=0, ge=0)
    negotiation_scenarios: NegotiationScenariosSchema = Field(default_factory=NegotiationScenariosSchema)
    notebooklm_studio: NotebookLMStudioSchema = Field(default_factory=NotebookLMStudioSchema)
    clauses: list[AuditClauseItem] = Field(default_factory=list)
    quote_ref: str = ""
    source_quote: str = ""
    redline_diff: RedlineDiffSchema = Field(default_factory=RedlineDiffSchema)

    @field_validator("risk_score", mode="before")
    @classmethod
    def _coerce_risk_score(cls, v: Any) -> int:
        try:
            score = int(round(float(v)))
            return max(0, min(100, score))
        except (TypeError, ValueError):
            return 50

    @field_validator("risk_level", mode="before")
    @classmethod
    def _normalize_risk_level(cls, v: Any) -> str:
        s = str(v or "").strip().upper()
        if "HIGH" in s or "CAO" in s:
            return "HIGH RISK"
        if "LOW" in s or "THẤP" in s or "THAP" in s:
            return "LOW RISK"
        return "MEDIUM RISK"

    @field_validator("clauses_reviewed", mode="before")
    @classmethod
    def _coerce_clauses_reviewed(cls, v: Any) -> int:
        try:
            return max(0, int(float(v)))
        except (TypeError, ValueError):
            return 0


class RedTeamFindingSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    issue: str = ""
    counterparty_argument: str = ""
    clause_ref: str = ""
    proposed_guardrail: str = ""
    severity: Literal["high", "medium", "low"] = "medium"

    @field_validator("severity", mode="before")
    @classmethod
    def _normalize_severity(cls, v: Any) -> str:
        s = str(v or "").strip().lower()
        if s in ("high", "cao", "critical"):
            return "high"
        if s in ("low", "thấp", "thap"):
            return "low"
        return "medium"


class RedTeamResponseSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    findings: list[RedTeamFindingSchema] = Field(default_factory=list)


class MissedClausesPatchSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    clauses: list[AuditClauseItem] = Field(default_factory=list)


class CitationRepairClauseItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ref: str = ""
    note: str = ""


class CitationRepairSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    executive_summary: str = ""
    recommendation: str = ""
    clauses: list[CitationRepairClauseItem] = Field(default_factory=list)


def validate_audit_payload(raw_data: dict[str, Any]) -> dict[str, Any]:
    """
    Validate & coerce an arbitrary LLM audit JSON dict through ContractAuditSchema.
    Preserves backward-compatible keys (`summary`, `scenarios`) and ensures strict types.
    """
    if not isinstance(raw_data, dict):
        raw_data = {}

    prepared = dict(raw_data)
    if not prepared.get("executive_summary") and prepared.get("summary"):
        prepared["executive_summary"] = str(prepared["summary"])

    # Coerce plain-string negotiation scenarios if an older/open-weight model outputs string values
    neg = prepared.get("negotiation_scenarios")
    if isinstance(neg, dict):
        fixed_neg: dict[str, Any] = {}
        defaults = {
            "aggressive": "Kịch bản Cứng rắn (Thế Áp Đảo)",
            "balanced": "Kịch bản Cân bằng (Win - Win)",
            "conservative": "Kịch bản Dự phòng (Thế Yếu)",
        }
        for key, def_title in defaults.items():
            val = neg.get(key)
            if isinstance(val, str):
                fixed_neg[key] = {"title": def_title, "strategy": val}
            elif isinstance(val, dict):
                fixed_neg[key] = {"title": val.get("title") or def_title, "strategy": str(val.get("strategy") or "")}
        if fixed_neg:
            prepared["negotiation_scenarios"] = fixed_neg

    # Guard against malformed list items in clauses / milestones / faq
    if isinstance(prepared.get("clauses"), list):
        prepared["clauses"] = [c for c in prepared["clauses"] if isinstance(c, dict)]
    else:
        prepared["clauses"] = []

    studio = prepared.get("notebooklm_studio")
    if isinstance(studio, dict):
        studio = dict(studio)
        if isinstance(studio.get("executive_briefing"), list):
            studio["executive_briefing"] = [str(x) for x in studio["executive_briefing"] if x]
        else:
            studio["executive_briefing"] = []
        if isinstance(studio.get("missing_clauses"), list):
            studio["missing_clauses"] = [str(x) for x in studio["missing_clauses"] if x]
        else:
            studio["missing_clauses"] = []
        if isinstance(studio.get("timeline_milestones"), list):
            studio["timeline_milestones"] = [x for x in studio["timeline_milestones"] if isinstance(x, dict)]
        else:
            studio["timeline_milestones"] = []
        if isinstance(studio.get("suggested_faq"), list):
            studio["suggested_faq"] = [x for x in studio["suggested_faq"] if isinstance(x, dict)]
        else:
            studio["suggested_faq"] = []
        prepared["notebooklm_studio"] = studio

    model_obj = ContractAuditSchema.model_validate(prepared)
    result = model_obj.model_dump()

    # Keep `summary` & `scenarios` aliases synchronized for backward compatibility
    result["summary"] = result["executive_summary"]
    result["scenarios"] = {
        "aggressive": result["negotiation_scenarios"]["aggressive"]["strategy"],
        "balanced": result["negotiation_scenarios"]["balanced"]["strategy"],
        "conservative": result["negotiation_scenarios"]["conservative"]["strategy"],
    }
    # Preserve any extra runtime metadata attached to raw_data
    for extra_key in (
        "verification",
        "retrieved_laws",
        "internal_contradictions",
        "document_injection_alerts",
        "devils_advocate",
        "trace_id",
        "cache_hit",
        "party_role",
        "prompt_version",
        "provider",
        "model_used",
    ):
        if extra_key in raw_data:
            result[extra_key] = raw_data[extra_key]
    return result
