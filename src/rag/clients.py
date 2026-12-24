"""Клиенты локальных моделей и внешний LLM с повторами OpenAI SDK."""

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import httpx
import openai
from qdrant_client import models as qm

from rag.config import EmbedderSettings, LLMSettings, RerankSettings
from rag.errors import DependencyUnavailable


def ping_url(url: str, timeout: float = 2.0) -> bool:
    try:
        httpx.get(f"{url}/models", timeout=timeout).raise_for_status()
    except httpx.HTTPError:
        return False
    return True


class HttpModel:
    def __init__(self, url: str, model: str, dependency: str) -> None:
        self.model, self.dependency = model, dependency
        self.client = httpx.Client(base_url=url, timeout=120)

    def post(self, path: str, **payload: Any) -> Any:
        try:
            response = self.client.post(path, json={"model": self.model, **payload})
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise DependencyUnavailable(self.dependency, str(exc)) from exc
        return response.json()

    def close(self) -> None:
        self.client.close()


class Embedder(HttpModel):
    def __init__(self, settings: EmbedderSettings) -> None:
        super().__init__(settings.url, settings.model, "embed")
        self.settings = settings

    @cached_property
    def dim(self) -> int:
        return len(self.embed(["dimension probe"])[0])

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), 16):
            batch = texts[start : start + 16]
            data = sorted(self.post("/embeddings", input=batch)["data"], key=lambda x: x["index"])
            if [x["index"] for x in data] != list(range(len(batch))):
                raise ValueError("неверный порядок эмбеддингов в ответе сервера")
            for item in data:
                vector = item["embedding"]
                norm = math.sqrt(sum(x * x for x in vector))
                if not norm or not math.isfinite(norm):
                    raise ValueError("эмбеддинг нулевой или содержит нечисловые значения")
                vectors.append([x / norm for x in vector])
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self.embed([self.settings.doc_template.format(text=t) for t in texts])

    def embed_query(self, query: str) -> list[float]:
        return self.embed([self.settings.query_template.format(query=query)])[0]


class BM25Encoder:
    @cached_property
    def model(self) -> Any:
        from fastembed import SparseTextEmbedding

        return SparseTextEmbedding("Qdrant/bm25")

    def encode_documents(self, texts: Sequence[str]) -> list[qm.SparseVector]:
        return [self.vector(x) for x in self.model.passage_embed(list(texts))]

    def encode_query(self, query: str) -> qm.SparseVector:
        return self.vector(next(iter(self.model.query_embed(query))))

    @staticmethod
    def vector(embedding: Any) -> qm.SparseVector:
        return qm.SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())


class Reranker(HttpModel):
    def __init__(self, settings: RerankSettings) -> None:
        super().__init__(settings.url, settings.model, "rerank")

    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        if not docs:
            return []
        body = self.post("/rerank", query=query, documents=list(docs), top_n=len(docs))
        scores = [0.0] * len(docs)
        for result in body["results"]:
            scores[result["index"]] = float(result["relevance_score"])
        return scores


@dataclass(frozen=True)
class ChatResult:
    text: str
    tokens_in: int
    tokens_out: int


class LLM:
    def __init__(self, settings: LLMSettings) -> None:
        key = os.environ.get(settings.api_key_env)
        if not key:
            raise DependencyUnavailable("llm", f"не задан {settings.api_key_env}")
        self.settings = settings
        self.client = openai.OpenAI(
            base_url=settings.base_url, api_key=key, timeout=settings.timeout_s, max_retries=2
        )

    def chat(self, system: str, user: str) -> ChatResult:
        try:
            response = self.client.chat.completions.create(
                model=self.settings.model,
                temperature=self.settings.temperature,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
        except openai.OpenAIError as exc:
            raise DependencyUnavailable("llm", str(exc)) from exc
        usage = response.usage
        return ChatResult(
            text=(response.choices[0].message.content or "").strip(),
            tokens_in=usage.prompt_tokens if usage else 0,
            tokens_out=usage.completion_tokens if usage else 0,
        )
