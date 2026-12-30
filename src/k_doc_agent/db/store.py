"""SQLite (FTS5 + Dense Vectors + Read-Only SQL Sandbox + Observability Ledger) store.

Also ships equivalent PostgreSQL + pgvector DDL in migrations/001_init_pgvector.sql for Docker Compose / Cloud deployment.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from k_doc_agent.ingest.law_fetcher import PUBLIC_DISCLOSURES

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|truncate|attach|detach|pragma|vacuum|reindex|grant|revoke|exec|execute|into\s+outfile|load_extension)\b",
    re.IGNORECASE,
)

ALLOWED_SQL_TABLES = {"statutes", "articles", "company_financials"}


def _tokenize_ko_fts(text: str) -> str:
    """Create space-delimited Korean + alphanumeric tokens + character bigrams for FTS5 BM25."""
    clean = re.sub(r"[^0-9A-Za-z가-힣]+", " ", text or "").strip().lower()
    words = clean.split()
    bigrams: list[str] = []
    for w in words:
        if len(w) >= 2 and re.search(r"[가-힣]", w):
            bigrams.extend(w[i : i + 2] for i in range(len(w) - 1))
    return " ".join(words + bigrams)


class KnowledgeStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self, readonly: bool = False) -> sqlite3.Connection:
        if readonly:
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        else:
            conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS statutes (
                    law_code TEXT PRIMARY KEY,
                    law_name TEXT NOT NULL,
                    effective_date TEXT NOT NULL,
                    lsi_seq TEXT NOT NULL,
                    article_count INTEGER NOT NULL,
                    source_url TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS articles (
                    doc_id TEXT PRIMARY KEY,
                    law_code TEXT NOT NULL,
                    law_name TEXT NOT NULL,
                    effective_date TEXT NOT NULL,
                    article_no TEXT NOT NULL,
                    article_title TEXT NOT NULL,
                    text TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    embedding_model TEXT DEFAULT '',
                    embedding_blob BLOB,
                    embedding_dim INTEGER DEFAULT 0
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts USING fts5(
                    doc_id UNINDEXED,
                    law_name,
                    article_no,
                    article_title,
                    tokens
                );

                CREATE TABLE IF NOT EXISTS company_financials (
                    corp_code TEXT NOT NULL,
                    corp_name TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    fiscal_year INTEGER NOT NULL,
                    revenue_eok INTEGER NOT NULL,
                    operating_profit_eok INTEGER NOT NULL,
                    rd_expense_eok INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    PRIMARY KEY (corp_code, fiscal_year)
                );

                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    created_at TEXT DEFAULT (datetime('now')),
                    query TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    route TEXT NOT NULL,
                    blocked INTEGER NOT NULL DEFAULT 0,
                    block_reason TEXT DEFAULT '',
                    citation_valid INTEGER NOT NULL DEFAULT 1,
                    latency_ms REAL NOT NULL,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    est_cost_usd REAL DEFAULT 0.0,
                    sql_executed TEXT DEFAULT ''
                );
                """
            )

    def seed_data(self, articles: list[dict], disclosures: list[dict] | None = None) -> dict[str, int]:
        disclosures = disclosures if disclosures is not None else PUBLIC_DISCLOSURES
        by_law: dict[str, dict[str, Any]] = {}
        with self._connect() as conn:
            conn.execute("DELETE FROM articles_fts")
            for a in articles:
                doc_id = f"{a['law_code']}:{a['article_no']}"
                by_law.setdefault(
                    a["law_code"],
                    {
                        "law_code": a["law_code"],
                        "law_name": a["law_name"],
                        "effective_date": a["effective_date"],
                        "lsi_seq": a["lsi_seq"],
                        "source_url": a["source_url"],
                        "count": 0,
                    },
                )["count"] += 1
                conn.execute(
                    """
                    INSERT INTO articles (doc_id, law_code, law_name, effective_date, article_no, article_title, text, source_url)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        law_name=excluded.law_name,
                        effective_date=excluded.effective_date,
                        article_title=excluded.article_title,
                        text=excluded.text,
                        source_url=excluded.source_url
                    """,
                    (
                        doc_id,
                        a["law_code"],
                        a["law_name"],
                        a["effective_date"],
                        a["article_no"],
                        a["article_title"],
                        a["text"],
                        a["source_url"],
                    ),
                )
                toks = _tokenize_ko_fts(f"{a['law_name']} {a['article_no']} {a['article_title']} {a['text']}")
                conn.execute(
                    "INSERT INTO articles_fts (doc_id, law_name, article_no, article_title, tokens) VALUES (?, ?, ?, ?, ?)",
                    (doc_id, a["law_name"], a["article_no"], a["article_title"], toks),
                )

            for s in by_law.values():
                conn.execute(
                    """
                    INSERT OR REPLACE INTO statutes (law_code, law_name, effective_date, lsi_seq, article_count, source_url)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (s["law_code"], s["law_name"], s["effective_date"], s["lsi_seq"], s["count"], s["source_url"]),
                )

            for d in disclosures:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO company_financials
                    (corp_code, corp_name, sector, fiscal_year, revenue_eok, operating_profit_eok, rd_expense_eok, source)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        d["corp_code"],
                        d["corp_name"],
                        d["sector"],
                        d["fiscal_year"],
                        d["revenue_eok"],
                        d["operating_profit_eok"],
                        d["rd_expense_eok"],
                        d["source"],
                    ),
                )
        return {"statutes": len(by_law), "articles": len(articles), "disclosures": len(disclosures)}

    def update_embeddings(self, vectors: dict[str, np.ndarray], model_name: str) -> int:
        updated = 0
        with self._connect() as conn:
            for doc_id, vec in vectors.items():
                arr = np.asarray(vec, dtype=np.float32)
                norm = np.linalg.norm(arr)
                if norm > 0:
                    arr = arr / norm
                conn.execute(
                    "UPDATE articles SET embedding_model=?, embedding_blob=?, embedding_dim=? WHERE doc_id=?",
                    (model_name, arr.tobytes(), int(arr.shape[0]), doc_id),
                )
                updated += 1
        return updated

    def load_all_articles(self) -> list[dict[str, Any]]:
        with self._connect(readonly=True) as conn:
            rows = conn.execute(
                "SELECT doc_id, law_code, law_name, effective_date, article_no, article_title, text, source_url, embedding_model, embedding_blob, embedding_dim FROM articles"
            ).fetchall()
        return [dict(r) for r in rows]

    def bm25_search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        toks = _tokenize_ko_fts(query).split()
        if not toks:
            return []
        # Use OR over unique informative tokens (deduped, capped) for recall
        uniq = list(dict.fromkeys(t for t in toks if len(t) >= 2))[:24]
        if not uniq:
            uniq = toks[:10]
        fts_query = " OR ".join(f'"{t}"' for t in uniq)
        with self._connect(readonly=True) as conn:
            rows = conn.execute(
                """
                SELECT doc_id, bm25(articles_fts) AS score
                FROM articles_fts
                WHERE articles_fts MATCH ?
                ORDER BY score ASC
                LIMIT ?
                """,
                (fts_query, top_k),
            ).fetchall()
        # SQLite bm25 is negative (more negative = better) -> convert to positive higher=better
        return [(r["doc_id"], float(-r["score"])) for r in rows]

    def validate_readonly_sql(self, sql: str) -> str:
        """Strictly validate a SELECT-only single statement against allowed public tables."""
        cleaned = sql.strip().rstrip(";").strip()
        if not cleaned:
            raise ValueError("Empty SQL query")
        if ";" in cleaned or "--" in cleaned or "/*" in cleaned:
            raise ValueError("Multiple statements or SQL comments are forbidden")
        if not re.match(r"^(select|with)\b", cleaned, re.IGNORECASE):
            raise ValueError("Only SELECT/WITH read-only queries are permitted")
        if FORBIDDEN_SQL_PATTERN.search(cleaned):
            raise ValueError("Forbidden SQL keyword detected")
        # Ensure no access to sqlite_master / traces
        low = cleaned.lower()
        if "sqlite_" in low or "traces" in low:
            raise ValueError("Access to internal or trace tables is forbidden")
        if not any(tbl in low for tbl in ALLOWED_SQL_TABLES):
            raise ValueError(f"Query must reference allowed tables: {sorted(ALLOWED_SQL_TABLES)}")
        if "limit" not in low:
            cleaned += " LIMIT 20"
        return cleaned

    def execute_readonly_sql(self, sql: str) -> tuple[str, list[dict[str, Any]]]:
        safe_sql = self.validate_readonly_sql(sql)
        with self._connect(readonly=True) as conn:
            rows = conn.execute(safe_sql).fetchall()
        return safe_sql, [dict(r) for r in rows]

    def record_trace(self, entry: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO traces
                (trace_id, query, provider, model, route, blocked, block_reason, citation_valid, latency_ms, prompt_tokens, completion_tokens, est_cost_usd, sql_executed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry["trace_id"],
                    entry["query"],
                    entry["provider"],
                    entry["model"],
                    entry["route"],
                    int(bool(entry.get("blocked", False))),
                    entry.get("block_reason", ""),
                    int(bool(entry.get("citation_valid", True))),
                    float(entry.get("latency_ms", 0.0)),
                    int(entry.get("prompt_tokens", 0)),
                    int(entry.get("completion_tokens", 0)),
                    float(entry.get("est_cost_usd", 0.0)),
                    entry.get("sql_executed", ""),
                ),
            )

    def get_trace_summary(self, limit: int = 30) -> dict[str, Any]:
        with self._connect(readonly=True) as conn:
            rows = [dict(r) for r in conn.execute("SELECT * FROM traces ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()]
            all_lat = [r["latency_ms"] for r in conn.execute("SELECT latency_ms FROM traces").fetchall()]
            stats = dict(
                conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total_requests,
                        SUM(blocked) AS blocked_requests,
                        AVG(citation_valid) AS citation_pass_rate,
                        SUM(est_cost_usd) AS total_cost_usd
                    FROM traces
                    """
                ).fetchone()
            )
        p50 = float(np.percentile(all_lat, 50)) if all_lat else 0.0
        p95 = float(np.percentile(all_lat, 95)) if all_lat else 0.0
        return {
            "total_requests": stats.get("total_requests") or 0,
            "blocked_requests": stats.get("blocked_requests") or 0,
            "citation_pass_rate": round(float(stats.get("citation_pass_rate") or 0.0), 4),
            "total_cost_usd": round(float(stats.get("total_cost_usd") or 0.0), 6),
            "p50_latency_ms": round(p50, 1),
            "p95_latency_ms": round(p95, 1),
            "recent": rows,
        }

    def health(self) -> dict[str, Any]:
        with self._connect(readonly=True) as conn:
            art_n = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
            emb_n = conn.execute("SELECT COUNT(*) FROM articles WHERE embedding_dim > 0").fetchone()[0]
            fin_n = conn.execute("SELECT COUNT(*) FROM company_financials").fetchone()[0]
            stat_n = conn.execute("SELECT COUNT(*) FROM statutes").fetchone()[0]
        return {
            "statutes": stat_n,
            "articles": art_n,
            "embedded_articles": emb_n,
            "company_financials": fin_n,
        }
