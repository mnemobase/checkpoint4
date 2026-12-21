"""История запросов: условия фильтра."""

from datetime import UTC, date, datetime, time

from sqlalchemy import ColumnElement

from app.db.models import Query, as_utc
from app.db.repositories import of_user
from rag.search.retriever import Mode


def _moment(bound: date | datetime, *, end: bool = False) -> datetime:
    """Включительная граница в UTC: дата — начало или (`end`) конец дня."""
    if isinstance(bound, datetime):
        return as_utc(bound)
    return datetime.combine(bound, time.max if end else time.min, UTC)


def history_filter(
    user_id: int | None,
    mode: Mode | None,
    date_from: date | datetime | None,
    date_to: date | datetime | None,
    q: str | None,
) -> list[ColumnElement[bool]]:
    """Условия выборки истории; `user_id=None` — запросы всех пользователей."""
    conds = of_user(user_id)
    if mode is not None:
        conds.append(Query.mode == mode)
    if date_from is not None:
        conds.append(Query.created_at >= _moment(date_from))
    if date_to is not None:
        conds.append(Query.created_at <= _moment(date_to, end=True))
    if q:
        conds.append(Query.question.icontains(q, autoescape=True))
    return conds
