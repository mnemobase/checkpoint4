"""Вопросы, история текущего пользователя и статистика."""

from typing import Annotated

from fastapi import APIRouter, Query

from app import services
from app.deps import CurrentUser, RAGDep, SessionDep
from app.models import Query as QueryRow
from app.schemas import AskRequest, AskResponse, DeletedOut, HistoryPage, StatsResponse

router = APIRouter(tags=["queries"])


@router.post(
    "/forward",
    response_model=AskResponse,
    responses={503: {"description": "Недоступны Qdrant или модель"}},
)
def forward(body: AskRequest, user: CurrentUser, session: SessionDep, rag: RAGDep) -> QueryRow:
    """Hybrid + reranker → LLM → ответ с источниками и запись истории."""
    return services.ask(session, rag, user.id, body)


@router.get("/history", response_model=HistoryPage)
def history(
    user: CurrentUser,
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> HistoryPage:
    return services.history(session, user.id, limit, offset)


@router.delete("/history", response_model=DeletedOut)
def clear_history(user: CurrentUser, session: SessionDep) -> DeletedOut:
    """Удаляет историю текущего пользователя; требуется JWT."""
    return DeletedOut(deleted=services.clear_history(session, user.id))


@router.get("/stats", response_model=StatsResponse)
def stats(user: CurrentUser, session: SessionDep) -> StatsResponse:
    """Число успешных вызовов /forward, отказы и p50/p90/p99 времени ответа в мс."""
    return services.stats(session, user.id)
