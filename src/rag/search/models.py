"""Модели поиска: эмбеддер и реранкер (llama.cpp по HTTP), BM25 (fastembed).

Сетевые сбои повторяются через tenacity, после исчерпания повторов —
`DependencyUnavailable`: embed | rerank.
"""

import logging
import math
from collections.abc import Callable, Sequence
from functools import cached_property
from typing import Any

import httpx
from qdrant_client import models as qm
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from rag.config import EmbedderSettings, RerankSettings
from rag.errors import DependencyUnavailable

logger = logging.getLogger(__name__)

_HTTP_TIMEOUT_S = 120.0
_EMBED_BATCH = 16
_MAX_ATTEMPTS = 5

WaitStrategy = Callable[[RetryCallState], float]
_DEFAULT_WAIT = wait_exponential(multiplier=1, max=30)


def _http_retryable(exc: BaseException) -> bool:
    """Сетевые сбои и 5xx повторяются, остальные ошибки HTTP — нет."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500
    return isinstance(exc, httpx.TransportError)


def ping_url(
    url: str, timeout: float = 2.0, get: Callable[..., httpx.Response] = httpx.get
) -> bool:
    """Отвечает ли сервер модели на `GET {url}/models` (без повторов; любая ошибка — `False`)."""
    try:
        get(f"{url}/models", timeout=timeout).raise_for_status()
    except Exception as exc:
        logger.warning("ping %s/models: %r", url, exc)
        return False
    return True


def _normalize(vec: Sequence[float]) -> list[float]:
    """Нормирует вектор до единичной длины; нулевой или нечисловой — `ValueError`."""
    norm = math.sqrt(sum(x * x for x in vec))
    if not norm or not math.isfinite(norm):
        raise ValueError("эмбеддинг нулевой или содержит нечисловые значения")
    return [x / norm for x in vec]


class _HttpModel[S: EmbedderSettings | RerankSettings]:
    """Общая часть HTTP-клиентов моделей: настройки, httpx-клиент и повторы."""

    dependency: str

    def __init__(
        self,
        settings: S,
        client: httpx.Client | None = None,
        retry_wait: WaitStrategy = _DEFAULT_WAIT,
    ) -> None:
        self._s = settings
        self._client = client or httpx.Client(base_url=settings.url, timeout=_HTTP_TIMEOUT_S)
        self._wait = retry_wait

    def ping(self, timeout: float = 2.0) -> bool:
        return ping_url(self._s.url, timeout, self._client.get)

    def _post(self, path: str, payload: dict[str, Any]) -> Any:
        """POST JSON с повторами; любая ошибка сети/HTTP → `DependencyUnavailable`."""
        try:
            for attempt in Retrying(
                retry=retry_if_exception(_http_retryable),
                stop=stop_after_attempt(_MAX_ATTEMPTS),
                wait=self._wait,
                reraise=True,
            ):
                with attempt:
                    response = self._client.post(path, json={"model": self._s.model, **payload})
                    response.raise_for_status()
        except httpx.HTTPError as exc:
            raise DependencyUnavailable(self.dependency, f"{self.dependency}: {exc}") from exc
        return response.json()


class Embedder(_HttpModel[EmbedderSettings]):
    """Dense-эмбеддер: `/embeddings` OpenAI-совместимого сервера."""

    dependency = "embed"

    @cached_property
    def dim(self) -> int:
        """Размерность векторов: её определяет пробный запрос."""
        return len(self._embed(["dimension probe"])[0])

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        """Один запрос `/embeddings`; нормированные векторы в порядке `inputs`."""
        data = sorted(
            self._post("/embeddings", {"input": inputs})["data"], key=lambda d: d["index"]
        )
        if [d["index"] for d in data] != list(range(len(inputs))):
            raise ValueError("сервер эмбеддингов вернул пропущенные или повторяющиеся индексы")
        return [_normalize(d["embedding"]) for d in data]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        prepared = [self._s.doc_template.format(text=t) for t in texts]
        return [
            vector
            for start in range(0, len(prepared), _EMBED_BATCH)
            for vector in self._embed(prepared[start : start + _EMBED_BATCH])
        ]

    def embed_query(self, q: str) -> list[float]:
        return self._embed([self._s.query_template.format(query=q)])[0]


def _to_qdrant(embedding: Any) -> qm.SparseVector:
    """fastembed `SparseEmbedding` (numpy-массивы) → `SparseVector` Qdrant."""
    return qm.SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())


class BM25Encoder:
    """Веса термов BM25 через fastembed; IDF применяет Qdrant (`Modifier.IDF`)."""

    @cached_property
    def _model(self) -> Any:
        """Создаётся при первом обращении (может скачать файлы)."""
        from fastembed import SparseTextEmbedding

        return SparseTextEmbedding("Qdrant/bm25")

    def encode_documents(self, texts: Sequence[str]) -> list[qm.SparseVector]:
        return [_to_qdrant(e) for e in self._model.passage_embed(list(texts))]

    def encode_query(self, text: str) -> qm.SparseVector:
        return _to_qdrant(next(iter(self._model.query_embed(text))))


class Reranker(_HttpModel[RerankSettings]):
    """Cross-encoder через `/rerank` (формат Jina/Cohere)."""

    dependency = "rerank"

    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        """Оценки `docs` относительно `query` в порядке входа (сервер сортирует по оценке)."""
        if not docs:
            return []
        body = self._post("/rerank", {"query": query, "documents": list(docs), "top_n": len(docs)})
        scores = [0.0] * len(docs)  # документ, которого нет в ответе, получает 0.0
        for result in body["results"]:
            scores[result["index"]] = float(result["relevance_score"])
        return scores
