"""Векторное хранилище Qdrant: dense (косинус) + sparse BM25, поиск bm25 / dense / hybrid."""

import os
import uuid
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal

import httpx
from qdrant_client import QdrantClient
from qdrant_client import models as qm
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from rag.config import QdrantSettings
from rag.errors import DependencyUnavailable
from rag.types import Chunk, Hit

DENSE = "dense"
SPARSE = "bm25"
_INDEXED_FIELDS = ("doc_id", "source_file", "chunk_id")
_TRANSPORT_ERRORS = (ResponseHandlingException, httpx.TransportError, ConnectionError)
_CONNECT_TIMEOUT = 5
_OPERATION_TIMEOUT = 60


@contextmanager
def _qdrant_errors() -> Iterator[None]:
    """Сбои транспорта и ответы 5xx → `DependencyUnavailable("qdrant")` (`with` или декоратор)."""
    try:
        yield
    except _TRANSPORT_ERRORS as exc:
        raise DependencyUnavailable("qdrant", f"Qdrant недоступен: {exc}") from exc
    except UnexpectedResponse as exc:
        if exc.status_code is not None and exc.status_code >= 500:
            raise DependencyUnavailable("qdrant", f"Qdrant вернул {exc.status_code}") from exc
        raise


def _match(key: str, value: str) -> qm.Filter:
    return qm.Filter(must=[qm.FieldCondition(key=key, match=qm.MatchValue(value=value))])


class VectorStore:
    """Одна коллекция Qdrant с чанками; векторы `dense` и `bm25`."""

    def __init__(self, client: QdrantClient, collection: str) -> None:
        self.client = client
        self.collection = collection

    @_qdrant_errors()
    def ensure(self, dim: int) -> None:
        """Создаёт коллекцию и payload-индексы, если их нет."""
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config={DENSE: qm.VectorParams(size=dim, distance=qm.Distance.COSINE)},
                sparse_vectors_config={SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
            )
        info = self.client.get_collection(self.collection)
        vectors = info.config.params.vectors
        existing = vectors[DENSE].size if isinstance(vectors, dict) else None
        if existing != dim:
            raise ValueError(
                f"у коллекции {self.collection} размерность {existing}, а нужна {dim}; "
                "переиндексируйте коллекцию"
            )
        missing = [f for f in _INDEXED_FIELDS if f not in (info.payload_schema or {})]
        with warnings.catch_warnings():  # локальный Qdrant тестов индексы не поддерживает
            warnings.filterwarnings("ignore", message="Payload indexes have no effect")
            for field in missing:
                self.client.create_payload_index(
                    self.collection,
                    field,
                    field_schema=qm.PayloadSchemaType.KEYWORD,
                    wait=True,
                )

    @_qdrant_errors()
    def upsert(
        self,
        chunks: list[Chunk],
        dense: list[list[float]],
        sparse: list[qm.SparseVector],
        batch: int = 256,
    ) -> None:
        """Записывает чанки с векторами. Id точки детерминирован: повторная запись чанка
        перезаписывает ту же точку."""
        points = [
            qm.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.chunk_id)),
                vector={DENSE: d, SPARSE: s},
                payload=c.model_dump(),
            )
            for c, d, s in zip(chunks, dense, sparse, strict=True)
        ]
        for start in range(0, len(points), batch):
            self.client.upsert(self.collection, points[start : start + batch], wait=True)

    @_qdrant_errors()
    def search(
        self,
        mode: Literal["bm25", "dense", "hybrid"],
        dense: list[float] | None,
        sparse: qm.SparseVector | None,
        limit: int,
        chunk_ids: list[str] | None = None,
    ) -> list[Hit]:
        """Поиск чанков; `chunk_ids` ограничивает выдачу перечисленными чанками.

        Гибридный режим: prefetch dense и BM25 по `limit * 4` кандидатов, слияние RRF."""
        query_filter = (
            qm.Filter(must=[qm.FieldCondition(key="chunk_id", match=qm.MatchAny(any=chunk_ids))])
            if chunk_ids is not None
            else None
        )
        vectors: dict[str, Any] = {DENSE: dense, SPARSE: sparse}
        if mode != "hybrid":
            vectors = {mode: vectors[mode]}
        if None in vectors.values():
            raise ValueError(f"для режима {mode} не передан нужный вектор")
        kwargs: dict[str, Any]
        if mode == "hybrid":
            kwargs = {
                "prefetch": [
                    qm.Prefetch(query=v, using=using, limit=limit * 4, filter=query_filter)
                    for using, v in vectors.items()
                ],
                "query": qm.FusionQuery(fusion=qm.Fusion.RRF),
            }
        else:
            kwargs = {"query": vectors[mode], "using": mode}
        response = self.client.query_points(
            self.collection,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
            **kwargs,
        )
        return [Hit(chunk=Chunk.model_validate(p.payload), score=p.score) for p in response.points]

    @_qdrant_errors()
    def delete_doc(self, doc_id: str) -> None:
        """Удаляет все чанки документа."""
        self.client.delete(
            self.collection,
            points_selector=qm.FilterSelector(filter=_match("doc_id", doc_id)),
            wait=True,
        )

    @_qdrant_errors()
    def exists(self) -> bool:
        """Создана ли коллекция (до первой индексации её нет)."""
        return self.client.collection_exists(self.collection)

    @_qdrant_errors()
    def count(self) -> int:
        """Число точек в коллекции; 0, если она ещё не создана."""
        if not self.exists():
            return 0
        return self.client.count(self.collection, exact=True).count

    @_qdrant_errors()
    def chunks(self, doc_id: str | None = None) -> list[Chunk]:
        """Все чанки (или одного документа) через scroll, для EDA."""
        result: list[Chunk] = []
        offset = None
        scroll_filter = _match("doc_id", doc_id) if doc_id is not None else None
        while True:
            points, offset = self.client.scroll(
                self.collection,
                scroll_filter=scroll_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            result.extend(Chunk.model_validate(p.payload) for p in points)
            if offset is None:
                return result


def connect(settings: QdrantSettings) -> QdrantClient:
    """Клиент Qdrant; доступность проверяется с коротким таймаутом, рабочий клиент — с длинным."""
    api_key = os.environ.get(settings.api_key_env) or None

    def make(timeout: int) -> QdrantClient:
        with warnings.catch_warnings():  # ключ по HTTP во внутренней сети
            warnings.filterwarnings("ignore", message="Api key is used with an insecure connection")
            return QdrantClient(
                url=settings.url, api_key=api_key, timeout=timeout, check_compatibility=False
            )

    with _qdrant_errors():
        probe = make(_CONNECT_TIMEOUT)
        try:
            probe.get_collections()
        finally:
            probe.close()
    return make(_OPERATION_TIMEOUT)
