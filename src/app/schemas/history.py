"""Схемы истории запросов и статистики."""

import re
from datetime import date, datetime
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict

from app.schemas.ask import SourceOut
from rag.search.retriever import Mode

_BARE_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _bare_date(value: Any) -> Any:
    """`YYYY-MM-DD` без времени — `date` (весь день), иначе Pydantic принял бы его за полночь."""
    if isinstance(value, str) and _BARE_DATE.fullmatch(value.strip()):
        return date.fromisoformat(value.strip())
    return value


# Граница фильтра по дате: дата (весь день) или момент времени (наивный — UTC).
DateBound = Annotated[datetime | date, BeforeValidator(_bare_date)]


class HistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    question: str
    mode: Mode
    k: int
    answer: str
    refused: bool
    sources: list[SourceOut]
    latency_ms: float
    tokens_in: int
    tokens_out: int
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
    by_mode: dict[Mode, int]
    refused: int
    latency_ms: LatencyQuantiles
