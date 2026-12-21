"""Статистика запросов: число вызовов, по режимам, отказы и перцентили задержки."""

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Query
from app.db.repositories import of_user
from app.schemas.history import LatencyQuantiles, StatsResponse
from rag.search.retriever import MODES


def stats(session: Session, user_id: int | None) -> StatsResponse:
    """Статистика по запросам пользователя (`user_id=None` — по всем)."""
    conds = of_user(user_id)
    by_mode = select(Query.mode, func.count()).where(*conds).group_by(Query.mode)
    counts = {mode: n for mode, n in session.execute(by_mode)}
    refused = select(func.count()).select_from(Query).where(Query.refused.is_(True), *conds)
    latencies = session.scalars(select(Query.latency_ms).where(*conds)).all()
    p50, p90, p99 = np.percentile(latencies or [0.0], [50, 90, 99]).tolist()
    return StatsResponse(
        total=sum(counts.values()),
        by_mode={mode: counts.get(mode, 0) for mode in MODES},
        refused=session.scalar(refused) or 0,
        latency_ms=LatencyQuantiles(p50=p50, p90=p90, p99=p99),
    )
