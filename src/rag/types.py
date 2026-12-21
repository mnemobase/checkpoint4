"""Общие типы сервиса: чанки, результаты поиска, ответы и вопросы eval-набора."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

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


class Question(BaseModel):
    """Вопрос eval-набора; лишние поля (evidence, figure_text_check) игнорируются."""

    model_config = ConfigDict(extra="ignore")

    id: str
    question: str
    reference: str
    language: str
    category: str
    difficulty: str
    answerable: bool
    source_file: str
    source_pages: list[int]
    source_sections: list[str]
    modality: str


def load_questions(path: Path) -> list[Question]:
    """Читает JSONL-файл с вопросами, пропуская пустые строки."""
    with path.open(encoding="utf-8") as f:
        return [Question.model_validate(json.loads(line)) for line in f if line.strip()]
