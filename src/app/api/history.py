"""История запросов пользователя и статистика."""

from typing import Annotated, Any

from fastapi import APIRouter, Query

from app.db import repositories
from app.db.models import Query as QueryRow
from app.db.models import User
from app.deps import CurrentUser, SessionDep, require_admin
from app.schemas.history import DateBound, DeletedOut, HistoryPage, StatsResponse
from app.services.history import history_filter
from app.services.stats import stats as compute_stats
from rag.search.retriever import Mode

router = APIRouter(tags=["history"])


def _scope(user: User) -> int | None:
    """Пользователь видит свои запросы, администратор — все (`None`)."""
    return None if user.role == "admin" else user.id


@router.get("/history", response_model=HistoryPage)
def history(
    user: CurrentUser,
    session: SessionDep,
    mode: Mode | None = None,
    date_from: Annotated[
        DateBound | None, Query(description="С этой даты (весь день) или момента; без зоны — UTC")
    ] = None,
    date_to: Annotated[
        DateBound | None, Query(description="По эту дату включительно или момент; без зоны — UTC")
    ] = None,
    q: Annotated[str | None, Query(description="Подстрока вопроса без учёта регистра")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    """История запросов (новые первыми) с фильтрами и пагинацией."""
    conds = history_filter(_scope(user), mode, date_from, date_to, q)
    return repositories.paginate(session, QueryRow, conds, limit, offset)


@router.delete("/history", response_model=DeletedOut)
def clear_history(
    user: CurrentUser,
    session: SessionDep,
    everything: Annotated[
        bool, Query(alias="all", description="Вся история (только администратор)")
    ] = False,
) -> DeletedOut:
    """Удаляет свою историю; администратор с `all=true` — всю."""
    if everything:
        require_admin(user)
    return DeletedOut(deleted=repositories.delete_queries(session, None if everything else user.id))


@router.get("/stats", response_model=StatsResponse)
def stats(
    user: CurrentUser,
    session: SessionDep,
) -> StatsResponse:
    """Число запросов, разбивка по режимам, отказы, p50/p90/p99 задержки (мс)."""
    return compute_stats(session, _scope(user))
