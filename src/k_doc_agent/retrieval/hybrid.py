"""Hybrid Retrieval Engine: BM25 (FTS5) + Dense Embeddings (Ollama qwen3-embedding) + RRF & Domain Reranker."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np

from k_doc_agent.config import settings
from k_doc_agent.db.store import KnowledgeStore


@dataclass
class RetrievedChunk:
    doc_id: str
    law_code: str
    law_name: str
    effective_date: str
    article_no: str
    article_title: str
    text: str
    source_url: str
    score: float
    method: str

    def citation_tag(self) -> str:
        return f"[{self.law_name} {self.article_no}]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "law_code": self.law_code,
            "law_name": self.law_name,
            "effective_date": self.effective_date,
            "article_no": self.article_no,
            "article_title": self.article_title,
            "citation": self.citation_tag(),
            "text": self.text,
            "source_url": self.source_url,
            "score": round(self.score, 4),
            "method": self.method,
        }


class EmbeddingClient:
    """Local Ollama dense embedding client with deterministic hashed fallback for offline CI."""

    def __init__(self, base_url: str | None = None, model: str | None = None, allow_fallback: bool = False):
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.embed_model
        self.allow_fallback = allow_fallback

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        try:
            with httpx.Client(timeout=60.0) as client:
                res = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model, "input": texts},
                )
                res.raise_for_status()
                embs = res.json()["embeddings"]
                arr = np.asarray(embs, dtype=np.float32)
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1.0, norms)
                return arr / norms
        except Exception:
            if not self.allow_fallback:
                raise
            return np.stack([self._hash_embed(t) for t in texts])

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    @staticmethod
    def _hash_embed(text: str, dim: int = 256) -> np.ndarray:
        vec = np.zeros(dim, dtype=np.float32)
        clean = re.sub(r"[^0-9A-Za-z가-힣]+", " ", text or "").lower()
        tokens = clean.split()
        for tok in tokens:
            for n in (tok, *(tok[i : i + 2] for i in range(max(0, len(tok) - 1)))):
                h = int(hashlib.blake2b(n.encode("utf-8"), digest_size=4).hexdigest(), 16)
                vec[h % dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


class HybridRetriever:
    def __init__(self, store: KnowledgeStore, embedder: EmbeddingClient | None = None):
        self.store = store
        self.embedder = embedder or EmbeddingClient(allow_fallback=True)
        self._articles_by_id: dict[str, dict[str, Any]] = {}
        self._doc_ids: list[str] = []
        self._matrix: np.ndarray | None = None
        self.reload()

    def reload(self) -> None:
        rows = self.store.load_all_articles()
        self._articles_by_id = {r["doc_id"]: r for r in rows}
        vecs: list[np.ndarray] = []
        ids: list[str] = []
        for r in rows:
            if r.get("embedding_blob") and r.get("embedding_dim"):
                vecs.append(np.frombuffer(r["embedding_blob"], dtype=np.float32))
                ids.append(r["doc_id"])
        self._doc_ids = ids
        self._matrix = np.vstack(vecs) if vecs else None

    def vector_search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        if self._matrix is None or not self._doc_ids:
            return []
        qvec = self.embedder.embed_one(query)
        if qvec.shape[0] != self._matrix.shape[1]:
            return []
        scores = self._matrix @ qvec
        k = min(top_k, len(self._doc_ids))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(self._doc_ids[i], float(scores[i])) for i in top_idx]

    def _rerank_score(self, query: str, doc: dict[str, Any], base_score: float) -> float:
        """Domain-aware reranker boosting exact law name, article number, and title overlap."""
        q_low = query.lower()
        q_terms = [t for t in re.findall(r"[가-힣a-z0-9]{2,}", q_low) if t not in {"무엇", "어떻게", "설명", "알려줘", "규정", "대해"}]
        boost = 0.0

        # Exact law name cue boost
        law_aliases = {
            "ai_basic_act": ["인공지능", "ai 기본법", "ai기본법", "고영향", "생성형 인공지능"],
            "pipa": ["개인정보", "정보주체", "개인정보보호법", "가명정보", "개인정보보호위원회"],
            "efta": ["전자금융", "전자지급", "접근매체", "선불전자지급수단", "전자금융거래법"],
            "icna": ["정보통신망", "침해사고", "스팸", "영리목적 광고성", "정보보호 관리체계", "isms"],
        }
        if any(alias in q_low for alias in law_aliases.get(doc["law_code"], [])):
            boost += 0.25

        # Exact article number mention boost (e.g., 제31조)
        art_mentions = re.findall(r"제\d+조(?:의\d+)?", query)
        if art_mentions and doc["article_no"] in art_mentions:
            boost += 0.60

        # Article title token overlap boost (strong bonus for exact title match)
        title_low = doc["article_title"].lower()
        if len(title_low) >= 3 and title_low in q_low:
            boost += 0.35
        if q_terms:
            title_hits = sum(1 for t in q_terms if t in title_low)
            body_low = doc["text"].lower()
            body_hits = sum(1 for t in q_terms if t in body_low)
            boost += 0.18 * (title_hits / len(q_terms)) + 0.12 * (body_hits / len(q_terms))

        return base_score + boost

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid_rrf_rerank") -> list[RetrievedChunk]:
        k_cand = max(top_k * 4, 20)
        if mode == "bm25":
            ranked = self.store.bm25_search(query, top_k=top_k)
        elif mode == "vector":
            ranked = self.vector_search(query, top_k=top_k)
        else:
            bm25_res = self.store.bm25_search(query, top_k=k_cand)
            vec_res = self.vector_search(query, top_k=k_cand)
            rrf_k = 60.0
            fused: dict[str, float] = {}
            for rank, (doc_id, _) in enumerate(bm25_res, 1):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
            for rank, (doc_id, _) in enumerate(vec_res, 1):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.25 / (rrf_k + rank)
            # Normalize RRF into ~[0, 1] scale before domain rerank
            max_rrf = max(fused.values()) if fused else 1.0
            reranked: list[tuple[str, float]] = []
            for doc_id, rrf_val in fused.items():
                doc = self._articles_by_id.get(doc_id)
                if not doc:
                    continue
                norm_base = rrf_val / max_rrf
                final_score = self._rerank_score(query, doc, norm_base)
                reranked.append((doc_id, final_score))
            reranked.sort(key=lambda x: -x[1])
            ranked = reranked[:top_k]

        chunks: list[RetrievedChunk] = []
        for doc_id, sc in ranked:
            doc = self._articles_by_id.get(doc_id)
            if not doc:
                continue
            chunks.append(
                RetrievedChunk(
                    doc_id=doc["doc_id"],
                    law_code=doc["law_code"],
                    law_name=doc["law_name"],
                    effective_date=doc["effective_date"],
                    article_no=doc["article_no"],
                    article_title=doc["article_title"],
                    text=doc["text"],
                    source_url=doc["source_url"],
                    score=sc,
                    method=mode,
                )
            )
        return chunks
