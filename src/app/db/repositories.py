"""Запросы к БД, общие для маршрутов и worker'а."""

from collections.abc import Sequence
from typing import Any, cast

from sqlalchemy import ColumnElement, CursorResult, delete, func, select, update
from sqlalchemy.orm import Session

from app.db.base import Base
from app.db.models import Document, Query


def paginate(
    s: Session, model: type[Base], conds: Sequence[ColumnElement[bool]], limit: int, offset: int
) -> dict[str, Any]:
    """Страница строк модели (новые первыми) и общее число под условиями — тело ответа API."""
    rows = select(model).where(*conds).order_by(model.__table__.c.id.desc())
    return {
        "items": s.scalars(rows.limit(limit).offset(offset)).all(),
        "total": s.scalar(select(func.count()).select_from(model).where(*conds)),
        "limit": limit,
        "offset": offset,
    }


def of_user(user_id: int | None) -> list[ColumnElement[bool]]:
    """Условие «запросы пользователя»; `None` — все пользователи."""
    return [] if user_id is None else [Query.user_id == user_id]


def delete_queries(s: Session, user_id: int | None) -> int:
    """Удаляет историю пользователя (или всю, если user_id=None); возвращает число строк."""
    result = cast(CursorResult[Any], s.execute(delete(Query).where(*of_user(user_id))))
    s.commit()
    return result.rowcount


def claim_next_document(s: Session) -> Document | None:
    """Берёт старейший pending-документ и помечает processing.

    FOR UPDATE SKIP LOCKED не даёт двум worker взять один документ (SQLite его игнорирует)."""
    doc = s.scalars(
        select(Document)
        .where(Document.status == "pending")
        .order_by(Document.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    ).first()
    if doc is not None:
        doc.status = "processing"
        s.commit()
    return doc


def requeue_processing(s: Session) -> int:
    """Возвращает в очередь документы, оставшиеся в processing после падения worker."""
    stmt = update(Document).where(Document.status == "processing").values(status="pending")
    result = cast(CursorResult[Any], s.execute(stmt))
    s.commit()
    return result.rowcount
