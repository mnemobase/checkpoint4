"""Типизированные запросы и ответы API."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from rag.types import Source


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RegisterIn(BaseModel):
    username: str = Field(pattern=r"^[a-z0-9_]{3,32}$")
    password: str = Field(min_length=8)


class UserOut(ORMModel):
    id: int
    username: str
    role: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]
    k: int | None = Field(default=None, ge=1, le=20)


class AskResponse(ORMModel):
    id: int
    answer: str
    refused: bool
    k: int
    sources: list[Source]
    latency_ms: float
    tokens_in: int
    tokens_out: int


class HistoryItem(AskResponse):
    question: str
    created_at: datetime


class HistoryPage(BaseModel):
    items: list[HistoryItem]
    total: int
    limit: int
    offset: int


class DeletedOut(BaseModel):
    deleted: int


class LatencyQuantiles(BaseModel):
    p50: float
    p90: float
    p99: float


class StatsResponse(BaseModel):
    total: int
    refused: int
    latency_ms: LatencyQuantiles


class DocumentOut(ORMModel):
    id: int
    filename: str
    status: Literal["pending", "processing", "ready", "failed"]
    error: str | None
    n_pages: int | None
    n_chunks: int | None
    parse_seconds: float | None
    created_at: datetime


class DocumentPage(BaseModel):
    items: list[DocumentOut]
    total: int
    limit: int
    offset: int


class ModelsInfo(BaseModel):
    llm: str
    embedder: str
    reranker: str
    vision: str | None
    ocr: bool


class InfoResponse(BaseModel):
    name: str = "rag-service"
    version: str = "0.1.0"
    description: str = "Ответы по документам с источниками: BM25 + dense + reranker + LLM."
    models: ModelsInfo


class HealthChecks(BaseModel):
    database: bool
    qdrant: bool
    embed: bool
    rerank: bool
    vision: bool


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    checks: HealthChecks
