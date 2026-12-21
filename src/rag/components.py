"""Сборка компонентов RAG для CLI, API, worker'а и ноутбуков."""

from dataclasses import dataclass
from functools import cached_property

from rag.config import Settings
from rag.llm.answer import Answerer
from rag.llm.client import LLM
from rag.search.models import BM25Encoder, Embedder, Reranker
from rag.search.retriever import Retriever
from rag.search.store import VectorStore, connect


@dataclass(frozen=True)
class Components:
    """Собранные компоненты сервиса; LLM и Answerer создаются при первом обращении,
    чтобы команды без LLM (например, `index`) работали без ключа API."""

    settings: Settings
    store: VectorStore
    embedder: Embedder
    bm25: BM25Encoder
    reranker: Reranker
    retriever: Retriever

    @cached_property
    def llm(self) -> LLM:
        return LLM(self.settings.llm)

    @cached_property
    def answerer(self) -> Answerer:
        return Answerer(self.llm, self.settings.retrieval.context_tokens)


def build_components(settings: Settings, *, collection: str | None = None) -> Components:
    """Единая сборка для CLI, API, worker и ноутбуков (`collection` по умолчанию из настроек)."""
    store = VectorStore(connect(settings.qdrant), collection or settings.qdrant.collection)
    embedder = Embedder(settings.embedder)
    bm25 = BM25Encoder()
    reranker = Reranker(settings.rerank)
    return Components(
        settings, store, embedder, bm25, reranker, Retriever(store, embedder, bm25, reranker)
    )
