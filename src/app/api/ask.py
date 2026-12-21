"""Вопрос-ответ (`/forward`) и поиск без LLM (`/retrieve`)."""

from typing import Any

from fastapi import APIRouter

from app.db.models import Query
from app.deps import ComponentsDep, CurrentUser, SessionDep
from app.schemas.ask import AskRequest, AskResponse, RetrieveResponse
from app.services import ask as service

router = APIRouter(tags=["ask"])

_UNAVAILABLE: dict[int | str, dict[str, Any]] = {
    503: {"description": "Недоступна зависимость (embed, rerank, qdrant, llm)"}
}


@router.post("/forward", response_model=AskResponse, responses=_UNAVAILABLE)
def forward(
    req: AskRequest,
    user: CurrentUser,
    session: SessionDep,
    components: ComponentsDep,
) -> Query:
    """Ответ на вопрос с источниками; запрос сохраняется в историю."""
    return service.ask(session, components, user.id, req)


@router.post("/retrieve", response_model=RetrieveResponse, responses=_UNAVAILABLE)
def retrieve(
    req: AskRequest,
    _user: CurrentUser,
    components: ComponentsDep,
) -> RetrieveResponse:
    """Только поиск фрагментов, без LLM; в историю не пишется."""
    return service.retrieve(components, req)
