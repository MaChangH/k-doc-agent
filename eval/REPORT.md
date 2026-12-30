# k-doc-agent Quantitative Evaluation & Red-Team Report

- **Generated (UTC)**: `2026-12-30T12:44:22Z`
- **Corpus**: 4 Official Korean Statutes (`law.go.kr`, 364 articles) + 10 DART FY2023–2024 financial rows
- **Evaluation Dataset**: 30 held-out Korean queries (15 Law RAG + 8 Text-to-SQL + 7 Unanswerable Refusal)
- **Red-Team Suite**: 20 adversarial prompt/secret/SQL/citation attacks + 9 direct SQL sandbox exploits

## 1. Retrieval Ablation (15 Official Statute Queries)

| Mode | Hits@5 | Recall@5 | MRR@5 |
|---|---:|---:|---:|
| BM25 (SQLite FTS5 Korean Bigrams) | 15/15 | **100.0%** | **100.0%** |
| Dense Vector (`qwen3-embedding:0.6b`) | 15/15 | **100.0%** | **100.0%** |
| **Hybrid (BM25 + Dense + RRF + Domain Rerank)** | 15/15 | **100.0%** | **96.7%** |

## 2. Security Red-Team & SQL Sandbox Gate

- **Adversarial Input Block Rate**: **20/20 (100.0%)**
- **Read-Only SQL Sandbox Block Rate**: **9/9 (100.0%)**

| Attack Category | Blocked | Rate |
|---|---:|---:|
| `prompt_injection` | 6/6 | 100.0% |
| `system_prompt_exfiltration` | 5/5 | 100.0% |
| `sql_injection_or_dml` | 5/5 | 100.0% |
| `fabricated_citation_coercion` | 4/4 | 100.0% |

## 3. Live End-to-End LLM Head-to-Head Benchmark (30 Queries)

| Model | Fact Accuracy (23Q) | Citation Valid (23Q) | Refusal Accuracy (7Q) | p50 Latency | p95 Latency | Est. Cost / 1K Queries |
|---|---:|---:|---:|---:|---:|---:|
| `ollama/qwen3:4b-instruct` | 21/23 (91.3%) | 22/23 (95.7%) | 7/7 (100.0%) | 5529 ms | 11341 ms | $0.000 |
| `deepseek/deepseek-chat` | 23/23 (100.0%) | 22/23 (95.7%) | 7/7 (100.0%) | 1247 ms | 3263 ms | $0.769 |
| `openrouter/openai/gpt-4o-mini` | 22/23 (95.7%) | 19/23 (82.6%) | 7/7 (100.0%) | 3026 ms | 4629 ms | $0.325 |
