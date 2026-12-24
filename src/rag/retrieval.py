"""Qdrant и единственный поиск: BM25 + dense (RRF) → reranker."""

import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cached_property

import httpx
from qdrant_client import QdrantClient
from qdrant_client import models as qm
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from rag.answer import Answerer
from rag.clients import LLM, BM25Encoder, Embedder, Reranker
from rag.config import Settings
from rag.errors import DependencyUnavailable
from rag.types import Chunk, Hit


@contextmanager
def qdrant_errors() -> Iterator[None]:
    try:
        yield
    except (ResponseHandlingException, httpx.TransportError, ConnectionError) as exc:
        raise DependencyUnavailable("qdrant", str(exc)) from exc
    except UnexpectedResponse as exc:
        if exc.status_code is not None and exc.status_code >= 500:
            raise DependencyUnavailable("qdrant", str(exc)) from exc
        raise


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str) -> None:
        self.client, self.collection = client, collection

    @qdrant_errors()
    def ensure(self, dim: int) -> None:
        if not self.exists():
            self.client.create_collection(
                self.collection,
                vectors_config={"dense": qm.VectorParams(size=dim, distance=qm.Distance.COSINE)},
                sparse_vectors_config={"bm25": qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
            )
        info = self.client.get_collection(self.collection)
        vectors = info.config.params.vectors
        if not isinstance(vectors, dict) or vectors["dense"].size != dim:
            raise ValueError("размерность коллекции не соответствует модели; нужен новый индекс")
        if "doc_id" not in (info.payload_schema or {}):
            self.client.create_payload_index(
                self.collection, "doc_id", field_schema=qm.PayloadSchemaType.KEYWORD, wait=True
            )

    @qdrant_errors()
    def upsert(
        self, chunks: list[Chunk], dense: list[list[float]], sparse: list[qm.SparseVector]
    ) -> None:
        points = [
            qm.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.chunk_id)),
                vector={"dense": d, "bm25": s},
                payload=c.model_dump(),
            )
            for c, d, s in zip(chunks, dense, sparse, strict=True)
        ]
        for start in range(0, len(points), 256):
            self.client.upsert(self.collection, points[start : start + 256], wait=True)

    @qdrant_errors()
    def search(self, dense: list[float], sparse: qm.SparseVector, limit: int) -> list[Hit]:
        response = self.client.query_points(
            self.collection,
            prefetch=[
                qm.Prefetch(query=dense, using="dense", limit=limit * 4),
                qm.Prefetch(query=sparse, using="bm25", limit=limit * 4),
            ],
            query=qm.FusionQuery(fusion=qm.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return [Hit(chunk=Chunk.model_validate(p.payload), score=p.score) for p in response.points]

    @qdrant_errors()
    def delete_doc(self, doc_id: str) -> None:
        self.client.delete(
            self.collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(
                    must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))]
                )
            ),
            wait=True,
        )

    @qdrant_errors()
    def exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    @qdrant_errors()
    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count if self.exists() else 0


class RAG:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = VectorStore(
            QdrantClient(
                url=settings.qdrant.url,
                api_key=os.environ.get(settings.qdrant.api_key_env) or None,
                timeout=60,
                check_compatibility=False,
            ),
            settings.qdrant.collection,
        )
        self.embedder = Embedder(settings.embedder)
        self.bm25 = BM25Encoder()
        self.reranker = Reranker(settings.rerank)

    @cached_property
    def answerer(self) -> Answerer:
        return Answerer(LLM(self.settings.llm), self.settings.retrieval.context_tokens)

    def search(self, question: str, k: int) -> list[Hit]:
        if self.store.count() == 0:
            return []
        hits = self.store.search(
            self.embedder.embed_query(question),
            self.bm25.encode_query(question),
            max(k, self.settings.rerank.candidates),
        )
        scores = self.reranker.score(question, [h.chunk.context_text for h in hits])
        rescored = [Hit(chunk=h.chunk, score=s) for h, s in zip(hits, scores, strict=True)]
        return sorted(rescored, key=lambda h: h.score, reverse=True)[:k]

    def close(self) -> None:
        self.store.client.close()
        self.embedder.close()
        self.reranker.close()
        if "answerer" in self.__dict__:
            self.answerer.llm.client.close()
