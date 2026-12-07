"""Hybrid retrieval for the live pipeline: bm25 + dense search fused with rrf, then cross-encoder reranking.
Same method as the "hybrid + rerank" setup in eval_retrieval.py (hit@5 0.95 vs 0.70 for dense alone).
"""

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

CANDIDATES = 20  # wider pool so fusion and reranking have something to reorder
RRF_K = 60  # common default for reciprocal rank fusion
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def tokenize(text: str) -> List[str]:
    """Lowercase words, keeping AD numbers and part numbers like 2026-0161 as one token."""
    return re.findall(r"[a-z0-9]+(?:[-/.][a-z0-9]+)*", text.lower())


def rrf_scores(rankings: List[List[int]], k: int = RRF_K) -> Dict[int, float]:
    """Fuse rankings by position only, so bm25 and cosine scores never need the same scale."""
    fused: Dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, 1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return fused


class HybridRetriever:
    """Retrieves chunks with bm25 + dense search and reranks them with a cross-encoder."""

    def __init__(self, vector_store, use_reranker: bool = True):
        self.vector_store = vector_store
        store = vector_store.vector_store.get(include=["documents", "metadatas"])
        self.texts: List[str] = store["documents"]
        self.metas: List[Dict[str, Any]] = store["metadatas"]
        self.index_of = {self._key(m): i for i, m in enumerate(self.metas)}

        # ADs are full of exact identifiers that embeddings tend to blur, keyword search catches them
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts])

        self.use_reranker = use_reranker
        self._reranker = None  # loaded on first query so imports stay fast in ci

    @staticmethod
    def _key(meta: Dict[str, Any]) -> Tuple[str, Any]:
        return (meta["source_file"], meta["chunk_index"])

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(RERANKER_MODEL)
        return self._reranker

    def _allowed(self, idx: int, metadata_filter: Optional[Dict[str, Any]]) -> bool:
        if not metadata_filter:
            return True
        return all(self.metas[idx].get(k) == v for k, v in metadata_filter.items())

    def _dense(self, question: str, metadata_filter: Optional[Dict[str, Any]]) -> List[int]:
        results = self.vector_store.similarity_search_with_score(
            query=question, k=CANDIDATES, filter=metadata_filter
        )
        found = (self.index_of.get(self._key(doc.metadata)) for doc, _ in results)
        return [idx for idx in found if idx is not None]

    def _keyword(self, question: str, metadata_filter: Optional[Dict[str, Any]]) -> List[int]:
        scores = self.bm25.get_scores(tokenize(question))
        ranked = (int(i) for i in np.argsort(scores)[::-1])
        return [i for i in ranked if self._allowed(i, metadata_filter)][:CANDIDATES]

    def retrieve(
        self, question: str, k: int = 5, metadata_filter: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[Document, float]]:
        """Return the top k chunks with their relevance score (cross-encoder, or rrf without reranker)."""
        fused = rrf_scores(
            [self._dense(question, metadata_filter), self._keyword(question, metadata_filter)]
        )
        candidates = sorted(fused, key=fused.get, reverse=True)[:CANDIDATES]
        if not candidates:
            return []

        if self.use_reranker:
            # cross-encoder reads question and chunk together, slower but more precise than embeddings
            scores = self.reranker.predict([(question, self.texts[i]) for i in candidates])
            picked = [(candidates[i], float(scores[i])) for i in np.argsort(scores)[::-1][:k]]
        else:
            picked = [(i, fused[i]) for i in candidates[:k]]

        return [
            (Document(page_content=self.texts[i], metadata=self.metas[i]), s) for i, s in picked
        ]
