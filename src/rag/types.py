"""Общие типы сервиса: чанки, результаты поиска, ответы."""

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel

# Точная фраза отказа: её ищет is_refusal и её требует системный промпт.
REFUSAL_PHRASE = "В документах нет ответа на этот вопрос."


def is_refusal(text: str) -> bool:
    """Текст содержит фразу отказа (без учёта регистра и конечной точки)."""
    return REFUSAL_PHRASE.rstrip(".").casefold() in text.casefold()


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    source_file: str
    idx: int
    text: str
    context_text: str
    headings: list[str]
    page_start: int | None
    page_end: int | None
    n_tokens: int
    modality: Literal["text", "table", "picture"] = "text"


class Hit(BaseModel):
    chunk: Chunk
    score: float


class Source(BaseModel):
    n: int
    chunk_id: str
    source_file: str
    page_start: int | None
    page_end: int | None
    text: str
    score: float


class Answer(BaseModel):
    text: str
    sources: list[Source]
    tokens_in: int
    tokens_out: int
    refused: bool


REFUSAL = Answer(text=REFUSAL_PHRASE, sources=[], tokens_in=0, tokens_out=0, refused=True)


def to_sources(hits: Sequence[Hit]) -> list[Source]:
    """Найденные чанки как источники с номерами ссылок с 1."""
    return [Source(n=n, score=h.score, **h.chunk.model_dump()) for n, h in enumerate(hits, 1)]
