"""Вопрос-ответ и поиск: retriever → answerer → запись в историю."""

import time

from sqlalchemy.orm import Session

from app.db.models import Query
from app.schemas.ask import AskRequest, RetrieveResponse, SourceOut
from rag.components import Components
from rag.errors import DependencyUnavailable
from rag.llm.answer import Answerer
from rag.types import REFUSAL, Hit, to_sources


def _search(components: Components, req: AskRequest) -> list[Hit]:
    """Поиск по индексу; пустой индекс (или ещё не созданная коллекция) — пустой результат."""
    if components.store.count() == 0:
        return []
    return components.retriever.search(
        req.question, req.mode, req.k, candidates=components.settings.rerank.candidates
    )


def _answerer(components: Components) -> Answerer:
    """Answerer с LLM; LLM без ключа API (`ValueError`) — `DependencyUnavailable("llm")`."""
    try:
        return components.answerer
    except ValueError as exc:
        raise DependencyUnavailable("llm", f"llm: {exc}") from exc


def ask(session: Session, components: Components, user_id: int, req: AskRequest) -> Query:
    """Отвечает на вопрос и сохраняет запрос в историю; без найденных фрагментов — отказ без LLM."""
    started = time.perf_counter()
    hits = _search(components, req)
    answer = _answerer(components).answer(req.question, hits) if hits else REFUSAL
    row = Query(
        user_id=user_id,
        question=req.question,
        mode=req.mode,
        k=req.k,
        answer=answer.text,
        refused=answer.refused,
        sources=[s.model_dump() for s in answer.sources],
        latency_ms=(time.perf_counter() - started) * 1000,
        tokens_in=answer.tokens_in,
        tokens_out=answer.tokens_out,
    )
    session.add(row)
    session.commit()
    return row


def retrieve(components: Components, req: AskRequest) -> RetrieveResponse:
    """Только поиск, без LLM и без записи в историю."""
    started = time.perf_counter()
    hits = _search(components, req)
    latency_ms = (time.perf_counter() - started) * 1000
    return RetrieveResponse(
        mode=req.mode,
        hits=[SourceOut(**s.model_dump()) for s in to_sources(hits)],
        latency_ms=latency_ms,
    )
