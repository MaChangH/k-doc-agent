"""CLI to seed SQLite store from official law.go.kr JSON and build dense embeddings via Ollama (or fallback)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from k_doc_agent.config import settings
from k_doc_agent.db.store import KnowledgeStore
from k_doc_agent.ingest.law_fetcher import fetch_official_laws
from k_doc_agent.retrieval.hybrid import EmbeddingClient


def build_index(
    raw_json_path: Path | None = None,
    db_path: Path | None = None,
    refresh_raw: bool = False,
    batch_size: int = 32,
    allow_fallback: bool = False,
    embedder: EmbeddingClient | None = None,
) -> dict:
    raw_path = raw_json_path or (settings.data_dir / "raw" / "korean_laws.json")
    sqlite_path = db_path or settings.sqlite_path

    if refresh_raw or not raw_path.exists():
        articles = fetch_official_laws(raw_path)
    else:
        payload = json.loads(raw_path.read_text(encoding="utf-8"))
        articles = payload["articles"] if isinstance(payload, dict) else payload

    store = KnowledgeStore(sqlite_path)
    seeded = store.seed_data(articles)

    embedder = embedder or EmbeddingClient(allow_fallback=allow_fallback)
    rows = store.load_all_articles()
    t0 = time.perf_counter()
    vectors: dict[str, np.ndarray] = {}
    used_model = embedder.model
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        texts = [
            f"{r['law_name']} {r['article_no']} {r['article_title']}\n{r['text'][:1200]}"
            for r in batch
        ]
        embs = embedder.embed_batch(texts)
        if embs.shape[1] == 256 and allow_fallback:
            used_model = "hash-fallback-256"
        for r, vec in zip(batch, embs, strict=True):
            vectors[r["doc_id"]] = vec

    updated = store.update_embeddings(vectors, used_model)
    elapsed_s = round(time.perf_counter() - t0, 2)
    dim = int(next(iter(vectors.values())).shape[0]) if vectors else 0
    return {
        "seeded": seeded,
        "embedded_articles": updated,
        "embedding_model": used_model,
        "embedding_dim": dim,
        "elapsed_s": elapsed_s,
        "health": store.health(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed k-doc-agent SQLite DB and compute dense embeddings.")
    parser.add_argument("--refresh-raw", action="store_true", help="Re-fetch official statutes from law.go.kr")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--allow-fallback", action="store_true", help="Allow hashed fallback if Ollama is unreachable")
    args = parser.parse_args(argv)

    summary = build_index(
        refresh_raw=args.refresh_raw,
        batch_size=args.batch_size,
        allow_fallback=args.allow_fallback,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
