"""
SecureDoc AI — Model Context Protocol (MCP) Legal Knowledge & Compliance Server

Exposes SecureDoc AI's MOJ-verified Vietnamese Legal RAG (591 statutory articles),
Smart PII Token Vault, and Deterministic Contract Contradiction Detector to external
AI agents (Claude Desktop, Cursor, Antigravity, internal enterprise agents).

Supports `fastmcp` / `mcp` SDK automatically when installed, with a built-in
zero-dependency JSON-RPC 2.0 MCP Stdio server fallback (`python -m src.mcp_legal_server`).
"""
from __future__ import annotations

import json
import sys
from typing import Any

from src.legal_kb import get_rag_engine
from src.privacy import redact_pii_vault
from src.contradictions import detect_internal_contradictions

SERVER_NAME = "securedoc-ai-legal-kb"
SERVER_VERSION = "2.1.0"
MCP_PROTOCOL_VERSION = "2024-11-05"


def search_vietnamese_law(query: str, top_k: int = 5) -> dict[str, Any]:
    """
    Search 591 Ministry of Justice-verified Vietnamese legal articles (vbpl.vn)
    using Hybrid BM25 + Dense Vector + Reciprocal Rank Fusion (k=60) + optional Reranker.
    """
    clean_q = (query or "").strip()
    if not clean_q:
        return {"query": "", "count": 0, "results": []}
    clamped_k = max(1, min(int(top_k or 5), 20))
    engine = get_rag_engine()
    hits = engine.retrieve_relevant_laws(clean_q, top_k=clamped_k)
    results = [
        {
            "law_id": item.get("law_id"),
            "law_name": item.get("law_name"),
            "code": item.get("code"),
            "article": item.get("article"),
            "title": item.get("title"),
            "content": item.get("content"),
            "category": item.get("category"),
            "source_url": item.get("source_url"),
            "reviewed_by_moj": item.get("reviewed_by_moj", True),
            "relevance_score": item.get("relevance_score", 0.0),
        }
        for item in hits
    ]
    return {
        "query": clean_q,
        "count": len(results),
        "index_version": engine.get_index_manifest().get("version"),
        "results": results,
    }


def redact_pii(text: str) -> dict[str, Any]:
    """
    Mask Vietnamese sensitive PII (phone numbers, 9/12-digit CCCD/CMND, emails, bank accounts)
    into deterministic tokens ([PHONE_01], [ID_01], ...) without false-masking contract sums.
    """
    raw = str(text or "")
    redacted_text, counts, vault = redact_pii_vault(raw)
    return {
        "redacted_text": redacted_text,
        "counts": counts,
        "total_masked": sum(counts.values()),
        "tokens_created": list(vault.keys()),
    }


def detect_contract_contradictions(text: str) -> dict[str, Any]:
    """
    Detect internal inconsistencies in Vietnamese contracts: digit-vs-word currency mismatches,
    conflicting payment deadlines, conflicting dispute resolution forums, and ghost clause references.
    """
    findings = detect_internal_contradictions(str(text or ""))
    return {
        "count": len(findings),
        "findings": findings,
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "search_vietnamese_law",
        "description": "Search 591 MOJ-verified Vietnamese statutory articles (Civil, Commercial, Labor, Enterprise, Personal Data, IP) via Hybrid BM25 + Dense RRF RAG.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Legal question, clause text, or statutory keyword in Vietnamese."},
                "top_k": {"type": "integer", "description": "Maximum articles to return (1-20, default 5).", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "redact_pii",
        "description": "Redact sensitive Vietnamese PII (phone, CCCD/ID, email, bank account) while preserving monetary contract amounts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Raw contract or message text to anonymize."},
            },
            "required": ["text"],
        },
    },
    {
        "name": "detect_contract_contradictions",
        "description": "Run deterministic checks for Vietnamese currency digit-vs-word mismatches, conflicting deadlines, forum conflicts, and phantom references.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Full Vietnamese contract text to inspect."},
            },
            "required": ["text"],
        },
    },
]

_TOOL_HANDLERS = {
    "search_vietnamese_law": lambda args: search_vietnamese_law(args.get("query", ""), args.get("top_k", 5)),
    "redact_pii": lambda args: redact_pii(args.get("text", "")),
    "detect_contract_contradictions": lambda args: detect_contract_contradictions(args.get("text", "")),
}


def build_fastmcp_app():
    """Return a FastMCP instance when `fastmcp` or `mcp` is installed, else None."""
    FastMCPCls = None
    try:
        from fastmcp import FastMCP as _FastMCP  # type: ignore
        FastMCPCls = _FastMCP
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as _OfficialFastMCP  # type: ignore
            FastMCPCls = _OfficialFastMCP
        except ImportError:
            return None

    mcp_app = FastMCPCls(SERVER_NAME)
    mcp_app.tool()(search_vietnamese_law)
    mcp_app.tool()(redact_pii)
    mcp_app.tool()(detect_contract_contradictions)
    return mcp_app


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Zero-dependency MCP JSON-RPC 2.0 protocol handler for stdio transport & deterministic unit tests."""
    method = msg.get("method", "")
    req_id = msg.get("id")

    # Notifications have no id and expect no response
    if req_id is None and method.startswith("notifications/"):
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_SCHEMAS}}
    if method == "tools/call":
        params = msg.get("params") or {}
        tool_name = params.get("name", "")
        arguments = params.get("arguments") or {}
        handler = _TOOL_HANDLERS.get(tool_name)
        if not handler:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown MCP tool: {tool_name}"},
            }
        try:
            payload = handler(arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Tool execution error: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_stdio_server() -> None:
    """Start the MCP server using FastMCP if installed, otherwise native JSON-RPC 2.0 stdio transport."""
    mcp_app = build_fastmcp_app()
    if mcp_app is not None:
        mcp_app.run()
        return

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            sys.stdout.write(json.dumps(err, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    run_stdio_server()
