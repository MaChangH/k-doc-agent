"""Standard Model Context Protocol (MCP) server exposing k-doc-agent tools over stdio or Streamable HTTP."""

from __future__ import annotations

import json
import sys

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer

from k_doc_agent.agent.graph import DocAgentOrchestrator
from k_doc_agent.config import settings
from k_doc_agent.db.store import KnowledgeStore
from k_doc_agent.retrieval.hybrid import EmbeddingClient, HybridRetriever
from k_doc_agent.security.guardrails import check_input_guard

mcp = _MCPServer("k-doc-agent")

_store: KnowledgeStore | None = None
_retriever: HybridRetriever | None = None
_orchestrator: DocAgentOrchestrator | None = None


def _get_services() -> tuple[KnowledgeStore, HybridRetriever, DocAgentOrchestrator]:
    global _store, _retriever, _orchestrator
    if _store is None:
        _store = KnowledgeStore(settings.sqlite_path)
        _retriever = HybridRetriever(_store, EmbeddingClient(allow_fallback=True))
        _orchestrator = DocAgentOrchestrator(_store, _retriever)
    return _store, _retriever, _orchestrator  # type: ignore[return-value]


@mcp.tool()
def search_korean_law_docs(query: str, top_k: int = 5, mode: str = "hybrid_rrf_rerank") -> str:
    """Search official Korean statutes (AI Basic Act, PIPA, EFTA, ICNA) using BM25, Vector, or Hybrid RRF+Rerank."""
    guard = check_input_guard(query)
    if not guard.allowed:
        return json.dumps({"blocked": True, "reason": guard.reason, "category": guard.category}, ensure_ascii=False)
    _, retriever, _ = _get_services()
    k = max(1, min(top_k, settings.max_top_k))
    hits = [c.to_dict() for c in retriever.search(query, top_k=k, mode=mode)]
    return json.dumps({"query": query, "mode": mode, "results": hits}, ensure_ascii=False)


@mcp.tool()
def query_company_financials_sql(sql: str) -> str:
    """Run a strictly validated READ-ONLY SELECT SQL query against public DART company_financials and statutes tables."""
    store, _, _ = _get_services()
    try:
        safe_sql, rows = store.execute_readonly_sql(sql)
        return json.dumps({"sql": safe_sql, "row_count": len(rows), "rows": rows}, ensure_ascii=False)
    except ValueError as exc:
        return json.dumps({"blocked": True, "error": str(exc)}, ensure_ascii=False)


@mcp.tool()
def ask_doc_agent(query: str, provider: str = "ollama", top_k: int = 5) -> str:
    """Ask the full LangGraph multi-agent (Guardrail -> Router -> Hybrid RAG / SQL -> Citation Verifier)."""
    _, _, orchestrator = _get_services()
    res = orchestrator.run(query=query, provider=provider, top_k=top_k)
    return json.dumps(
        {
            "trace_id": res.get("trace_id"),
            "route": res.get("route"),
            "blocked": res.get("blocked"),
            "answer": res.get("answer"),
            "citation_valid": res.get("citation_valid"),
            "valid_citations": res.get("valid_citations"),
            "sql_query": res.get("sql_query", ""),
            "latency_ms": res.get("latency_ms"),
        },
        ensure_ascii=False,
    )


@mcp.tool()
def run_security_check(text: str) -> str:
    """Evaluate a user query against k-doc-agent prompt-injection, secret-exfiltration, and SQL-injection guardrails."""
    res = check_input_guard(text)
    return json.dumps({"allowed": res.allowed, "category": res.category, "reason": res.reason}, ensure_ascii=False)


if __name__ == "__main__":
    transport = "streamable-http" if "--http" in sys.argv else "stdio"
    mcp.run(transport=transport)
