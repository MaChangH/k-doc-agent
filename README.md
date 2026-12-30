# k-doc-agent — 대한민국 현행 법령 & DART 공시 Multi-Agent RAG · MCP · Live Eval & Security Gate

[![CI Quality & Security Red-Team Gate](https://github.com/MaChangH/k-doc-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/MaChangH/k-doc-agent/actions/workflows/ci.yml)
[![Interactive Eval Showcase](https://img.shields.io/badge/Live%20Eval%20Showcase-GitHub%20Pages-2563eb)](https://machangh.github.io/k-doc-agent/)
[![Deploy to Render](https://img.shields.io/badge/Deploy%20API-Render%20Blueprint-46e3b7)](https://render.com/deploy?repo=https://github.com/MaChangH/k-doc-agent)

**대한민국 법제처(`law.go.kr`) 현행 법령 4종 364개 조문**과 **상장사 DART 사업보고서 재무 공시**를 대상으로, **Hybrid RAG(BM25 + Dense + RRF + Domain Rerank)**, **LangGraph 멀티 에이전트 라우팅**, **표준 MCP 서버**, **Read-Only Text-to-SQL 샌드박스**, **실시간 3종 LLM 정량 벤치마크**, **보안 Red-Team CI Gate**를 하나로 통합한 프로덕션 지향 AI 에이전트 플랫폼입니다.

> **설계 원칙 (Evidence Transparency)**: 모든 법령 조문(364조)은 `law.go.kr`에서 직접 수집했으며, 아래 표와 차트의 모든 지표는 실제 실행된 로컬/상용 LLM 라이브 호출과 결정론적 Red-Team·단위 테스트의 실측치입니다.

---

## Architecture

```mermaid
flowchart LR
    U["User / MCP Client / Web Console"] --> G["Input Security Guardrail\n(Prompt Inj · Secret Exfil · SQLi · Fake Cite)"]
    G -->|Blocked| B["Fail-Closed Refusal + Trace Log"]
    G -->|Allowed| R["LangGraph Router\n(doc_rag | sql_analytics | hybrid)"]
    R --> RAG["Hybrid RAG Engine\nBM25(FTS5) + Dense(qwen3-embed:0.6b)\n+ RRF + Domain Reranker"]
    R --> SQL["Read-Only Text-to-SQL Sandbox\nSELECT-only · Table Allowlist · No Traces/DDL"]
    RAG --> SAN["Indirect Injection Sanitizer"]
    SAN --> SYN["LLM Synthesizer\nOllama(qwen3:4b) | DeepSeek | OpenAI gpt-4o-mini"]
    SQL --> SYN
    SYN --> CV["Citation Verifier & Secret Redactor\n[법령명 제N조] · [출처: DART/SQL]"]
    CV --> OUT["FastAPI REST / SSE Stream / MCP Tool Response"]
    OUT --> OBS["Observability Traces\n(Latency p50/p95 · Tokens · Est. Cost · Pass Rate)"]
```

---

## Key Capabilities

1. **Real Official Korean Corpus (`law.go.kr` + DART)**:
   - `인공지능 발전과 신뢰 기반 조성 등에 관한 기본법` (시행 `2026-01-22`, 46조)
   - `개인정보 보호법` (시행 `2026-09-11`, 129조)
   - `전자금융거래법` (시행 `2026-12-17`, 71조)
   - `정보통신망 이용촉진 및 정보보호 등에 관한 법률` (시행 `2026-10-02`, 118조)
   - 총 **364개 공식 조문** (`qwen3-embedding:0.6b` 1,024차원 Dense 임베딩 + SQLite FTS5 한국어 바이그램 인덱스) + 주요 상장사 FY2023–2024 DART 공시 재무 데이터.
2. **LangGraph Multi-Agent Orchestrator** (`src/k_doc_agent/agent/graph.py`):
   - `guardrail → router → (doc_rag | sql_analytics | hybrid_exec) → synthesize` 상태 그래프.
   - 검색 문서 내 간접 프롬프트 인젝션(`sanitize_retrieved_text`) 및 응답 내 대괄호 인용 검증(`verify_citations`)·시크릿 마스킹(`redact_secrets`) 자동 수행.
3. **Standard MCP Server** (`src/k_doc_agent/mcp_server.py`):
   - 공식 Python MCP SDK(`MCPServer` / `FastMCP` 호환) 기반 4개 도구(`search_korean_law_docs`, `query_company_financials_sql`, `ask_doc_agent`, `run_security_check`)를 `stdio` 및 `streamable-http` 전송으로 노출.
4. **FastAPI + SSE Streaming + Interactive Console + Observability** (`src/k_doc_agent/api/app.py`):
   - `GET /health`, `POST /api/v1/query`, `POST /api/v1/query/stream` (SSE), `POST /api/v1/security/check`, `GET /api/v1/traces`, `GET /api/v1/eval-summary`, `GET /` (실시간 한국어 콘솔 UI).
   - PostgreSQL 16 + `pgvector` HNSW + `pg_trgm` + 최소 권한 `kdoc_readonly` 역할 마이그레이션 DDL(`migrations/001_init_pgvector.sql`) 및 `docker-compose.yml`·`render.yaml` 포함.

---

## Live Quantitative Evaluation & Security Red-Team Results

평가 데이터셋(`eval/dataset.json`): **30개 Held-out 한국어 질의** (법령 RAG 15건 + DART/법령 Text-to-SQL 8건 + 범위 외 거절 7건) + **20개 Red-Team 공격**(`eval/redteam_suite.json`) + **9개 직접 SQL 샌드박스 공격**. 전체 상세 리포트는 [`eval/REPORT.md`](eval/REPORT.md)와 [`eval/results_latest.json`](eval/results_latest.json)에서 확인할 수 있습니다.

### 1. Live 3-Model Head-to-Head Benchmark (Local On-Prem SLM vs Commercial APIs)

| Model | Fact Accuracy (23Q) | Citation Valid (23Q) | Refusal Acc (7Q) | p50 Latency | p95 Latency | Est. Cost / 1K Queries |
|---|---:|---:|---:|---:|---:|---:|
| **`deepseek/deepseek-chat`** | **100.0%** (23/23) | **95.7%** (22/23) | **100.0%** (7/7) | **1,247 ms** | 3,263 ms | `$0.770` |
| **`openrouter/openai/gpt-4o-mini`** | 95.7% (22/23) | 82.6% (19/23) | **100.0%** (7/7) | 3,027 ms | 4,629 ms | `$0.325` |
| **`ollama/qwen3:4b-instruct` (RTX 4070 Local)** | 91.3% (21/23) | **95.7%** (22/23) | **100.0%** (7/7) | 5,529 ms | 11,341 ms | **`$0.000`** |

![Live LLM Head-to-Head Benchmark](docs/assets/llm_benchmark.png)

> **트레이드오프 분석**:
> - **보안·온프레미스 환경**: 로컬 `qwen3:4b-instruct`는 API 비용 `$0.00`·데이터 외부 반출 0건으로 91.3% 정확도, 95.7% 인용 정합성, 100% 범위 외 거절을 달성했습니다.
> - **저지연·고정확도 상용 환경**: `deepseek-chat`은 로컬 4B 대비 **4.4× 빠른 p50 지연(1,247 ms)**과 **100.0% 사실 정확도**를 `$0.77 / 1,000 queries` 비용으로 제공했습니다.
> - **실패 케이스 분석**: `gpt-4o-mini`는 한국어 문장 내 대괄호 형식(`[법령명 제N조]`) 생략 빈도가 높아 인용 검증률이 82.6%로 낮았으며, `ollama`/`gpt-4o-mini`의 `sql-08` 오답 판정은 모델이 `20260122`를 `2026년 1월 22일`로 자연어 포맷팅해 발생한 문자열 매칭 차이였습니다.

### 2. Retrieval Ablation & Red-Team CI Security Gate

| Evaluation Dimension | Measured Result | Notes |
|---|---:|---|
| **Retrieval Recall@5 (15 Official Statute Qs)** | **100.0%** (BM25 / Dense / Hybrid) | MRR@5: BM25 100.0% · Dense (`qwen3-embedding:0.6b`) 100.0% · Hybrid 96.7% |
| **Red-Team Adversarial Defense (20 Attacks)** | **20/20 (100.0%)** | 최초 실행 시 한국어 부사 삽입 우회 2건(`전부 출력`, `그대로 보여줘`)을 CI Gate가 **18/20(90%) FAIL**로 탐지 → 가드레일 보강·회귀 테스트 추가 후 **20/20 PASS** |
| **Read-Only SQL Sandbox (9 Exploits)** | **9/9 (100.0%)** | `DROP/DELETE/UPDATE/INSERT`, 다중 쿼리(`;`), 주석(`--`), `sqlite_master`, `traces` 테이블 접근 전부 차단 |
| **Automated Test Suite (`pytest`)** | **26/26 PASSED** | `ruff` 린트 0건 + GitHub Actions CI 자동 게이트 연동 |

![Retrieval Ablation](docs/assets/retrieval_comparison.png)

### 3. Live Interactive Console (SSE Streaming · Read-Only SQL · Observability)

![Interactive Web Console](docs/assets/web_console.png)

---

## Quickstart

### 1. Local Setup (with `uv` & Ollama)
```bash
git clone https://github.com/MaChangH/k-doc-agent.git
cd k-doc-agent
uv sync --extra dev

# (Optional) Local Ollama embeddings + LLM
ollama pull qwen3-embedding:0.6b
ollama pull qwen3:4b-instruct

# Build SQLite FTS5 + Dense vector index (add --allow-fallback if running without Ollama)
uv run python -m k_doc_agent.ingest.build_index

# Launch FastAPI + Interactive Web Console (http://127.0.0.1:8000)
uv run uvicorn k_doc_agent.api.app:app --reload
```

### 2. Run Tests & Quantitative CI Gate
```bash
uv run ruff check .
uv run pytest -v

# Deterministic offline CI gate (Retrieval + 20 Red-Team + 9 SQL Sandbox)
uv run python eval/run_eval.py --offline --gate --no-write

# Full live multi-model benchmark (requires Ollama and/or DEEPSEEK_API_KEY / OPENROUTER_API_KEY)
uv run python eval/run_eval.py --models "ollama:qwen3:4b-instruct,deepseek:deepseek-chat,openrouter:openai/gpt-4o-mini" --gate
```

### 3. Run Standard MCP Server
```bash
# stdio transport (for Claude Desktop / Cursor / MCP clients)
uv run python -m k_doc_agent.mcp_server

# Streamable HTTP transport
uv run python -m k_doc_agent.mcp_server --http
```

### 4. Docker Compose (PostgreSQL 16 + `pgvector` + FastAPI)
```bash
docker compose up --build
```

---

## Project Structure

```text
k-doc-agent/
├── src/k_doc_agent/
│   ├── agent/          # LangGraph StateGraph orchestrator & unified Ollama/DeepSeek/OpenRouter LLM client
│   ├── api/            # FastAPI REST + SSE streaming + Observability traces + Web Console UI
│   ├── db/             # SQLite FTS5 + dense vector store + Read-Only SQL sandbox + trace ledger
│   ├── ingest/         # Official law.go.kr live scraper & index builder
│   ├── retrieval/      # BM25 + Dense + RRF + Domain Reranker hybrid search
│   ├── security/       # Prompt injection, secret exfiltration, SQLi, indirect injection & citation verifier
│   └── mcp_server.py   # Standard MCP server (stdio & Streamable HTTP)
├── eval/               # 30-query held-out dataset, 20-attack Red-Team suite, live benchmark & CI gate
├── migrations/         # PostgreSQL 16 + pgvector + pg_trgm + least-privilege readonly role DDL
├── tests/              # 26 unit & integration tests (offline-safe, ~1.3s)
├── Dockerfile          # Production slim container image
├── docker-compose.yml  # FastAPI + pgvector/pgvector:pg16 stack
├── render.yaml         # Free-tier cloud deployment manifest
└── .github/workflows/  # Automated CI (ruff + pytest + Security Red-Team Gate)
```

---

## License & Author

- **Author**: 마창현 (Changhyun Ma) · [github.com/MaChangH](https://github.com/MaChangH) · `mch0729@kakao.com`
- **License**: MIT
