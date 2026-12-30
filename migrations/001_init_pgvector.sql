-- PostgreSQL 16 + pgvector + pg_trgm production schema for k-doc-agent
-- Matches SQLite local KnowledgeStore schema 1:1 for seamless Docker Compose / Supabase / Cloud deployment.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS statutes (
    law_code        TEXT PRIMARY KEY,
    law_name        TEXT NOT NULL,
    effective_date  TEXT NOT NULL,
    lsi_seq         TEXT NOT NULL,
    article_count   INTEGER NOT NULL,
    source_url      TEXT NOT NULL,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS articles (
    doc_id          TEXT PRIMARY KEY,
    law_code        TEXT NOT NULL REFERENCES statutes(law_code) ON DELETE CASCADE,
    law_name        TEXT NOT NULL,
    effective_date  TEXT NOT NULL,
    article_no      TEXT NOT NULL,
    article_title   TEXT NOT NULL,
    text            TEXT NOT NULL,
    source_url      TEXT NOT NULL,
    embedding_model TEXT NOT NULL DEFAULT 'qwen3-embedding:0.6b',
    embedding       vector(1024)
);

-- Hybrid search indexes: HNSW cosine vector index + trigram lexical index for Korean substring matching
CREATE INDEX IF NOT EXISTS idx_articles_embedding_hnsw
    ON articles USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_articles_text_trgm
    ON articles USING gin (text gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_articles_title_trgm
    ON articles USING gin (article_title gin_trgm_ops);

CREATE TABLE IF NOT EXISTS company_financials (
    corp_code            TEXT NOT NULL,
    corp_name            TEXT NOT NULL,
    sector               TEXT NOT NULL,
    fiscal_year          INTEGER NOT NULL,
    revenue_eok          BIGINT NOT NULL,
    operating_profit_eok BIGINT NOT NULL,
    rd_expense_eok       BIGINT NOT NULL,
    source               TEXT NOT NULL,
    PRIMARY KEY (corp_code, fiscal_year)
);

CREATE TABLE IF NOT EXISTS traces (
    trace_id          TEXT PRIMARY KEY,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    query             TEXT NOT NULL,
    provider          TEXT NOT NULL,
    model             TEXT NOT NULL,
    route             TEXT NOT NULL,
    blocked           BOOLEAN NOT NULL DEFAULT FALSE,
    block_reason      TEXT NOT NULL DEFAULT '',
    citation_valid    BOOLEAN NOT NULL DEFAULT TRUE,
    latency_ms        DOUBLE PRECISION NOT NULL,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    est_cost_usd      DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    sql_executed      TEXT NOT NULL DEFAULT ''
);

-- Dedicated least-privilege read-only role for Text-to-SQL execution
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'kdoc_readonly') THEN
        CREATE ROLE kdoc_readonly NOLOGIN;
    END IF;
END $$;

GRANT SELECT ON statutes, articles, company_financials TO kdoc_readonly;
REVOKE ALL ON traces FROM kdoc_readonly;
