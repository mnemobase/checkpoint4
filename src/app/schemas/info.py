"""Схемы описания сервиса и проверки готовности."""

from typing import Literal

from pydantic import BaseModel

from rag.search.retriever import Mode


class ModelsInfo(BaseModel):
    llm: str
    embedder: str
    reranker: str
    vision: str


class ModeInfo(BaseModel):
    name: Mode
    description: str


class DatasetInfo(BaseModel):
    version: int
    n_questions: int


class InfoResponse(BaseModel):
    name: str
    description: str
    version: str
    models: ModelsInfo
    modes: list[ModeInfo]
    dataset: DatasetInfo


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    checks: dict[str, bool]
