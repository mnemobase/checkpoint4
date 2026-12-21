"""Схемы вопроса, ответа и поиска."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from rag.search.retriever import Mode
from rag.types import Source

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class AskRequest(BaseModel):
    question: Question
    mode: Mode = "hybrid_rerank"
    k: int = Field(default=8, ge=1, le=20)


class SourceOut(Source):
    """Источник ответа: номер ссылки [n], чанк, файл, страницы, текст и оценка."""


class AskResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    answer: str
    refused: bool
    mode: Mode
    k: int
    sources: list[SourceOut]
    latency_ms: float
    tokens_in: int
    tokens_out: int


class RetrieveResponse(BaseModel):
    mode: Mode
    hits: list[SourceOut]
    latency_ms: float
