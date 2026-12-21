"""Поиск по чанкам в четырёх режимах: bm25, dense, hybrid и hybrid с реранкингом."""

from typing import Literal

from rag.search.models import BM25Encoder, Embedder, Reranker
from rag.search.store import VectorStore
from rag.types import Hit

Mode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]

MODES: dict[Mode, str] = {
    "bm25": "Лексический поиск BM25 по ключевым словам",
    "dense": "Семантический поиск по плотным эмбеддингам",
    "hybrid": "Гибрид BM25 и dense со слиянием результатов (RRF)",
    "hybrid_rerank": "Гибридный поиск с переранжированием кросс-энкодером",
}


class Retriever:
    """Достаёт из хранилища k наиболее релевантных чанков выбранным режимом."""

    def __init__(
        self, store: VectorStore, embedder: Embedder, bm25: BM25Encoder, reranker: Reranker
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.bm25 = bm25
        self.reranker = reranker

    def search(
        self,
        query: str,
        mode: Mode,
        k: int,
        candidates: int = 15,
        chunk_ids: list[str] | None = None,
    ) -> list[Hit]:
        """Возвращает до `k` чанков; `chunk_ids` ограничивает поиск перечисленными чанками.

        `hybrid_rerank` сортирует `max(k, candidates)` кандидатов по оценке реранкера. Его
        ошибка пробрасывается: тихий откат исказил бы метрики режима."""
        dense = self.embedder.embed_query(query) if mode != "bm25" else None
        sparse = self.bm25.encode_query(query) if mode != "dense" else None
        if mode != "hybrid_rerank":
            return self.store.search(mode, dense, sparse, k, chunk_ids)
        hits = self.store.search("hybrid", dense, sparse, max(k, candidates), chunk_ids)
        scores = self.reranker.score(query, [h.chunk.context_text for h in hits])
        rescored = [Hit(chunk=h.chunk, score=s) for h, s in zip(hits, scores, strict=True)]
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored[:k]
