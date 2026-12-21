"""Схемы документов."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

DocumentStatus = Literal["pending", "processing", "ready", "failed"]


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    status: DocumentStatus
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


class DuplicateOut(BaseModel):
    detail: str
    document_id: int
