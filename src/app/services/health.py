"""Проверка готовности зависимостей для `/health`: все проверки идут параллельно."""

import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.schemas.info import HealthResponse
from rag.components import Components
from rag.search.models import ping_url

logger = logging.getLogger(__name__)

PROBE_TIMEOUT_S = 2.0
# Проверка, не успевшая за общий предел, считается неуспешной: /health отвечает не дольше ~2.5 с.
DEADLINE_S = 2.5

Probe = Callable[[], bool]


def _safe(name: str, probe: Probe) -> bool:
    try:
        ok = bool(probe())
    except Exception as exc:
        logger.warning("health: проверка %s упала: %r", name, exc)
        return False
    if not ok:
        logger.warning("health: %s не отвечает", name)
    return ok


def _postgres(session_factory: Callable[[], Session]) -> bool:
    with session_factory() as session:
        session.execute(text("SELECT 1"))
    return True


def check_health(
    session_factory: Callable[[], Session], get_components: Callable[[], Components]
) -> HealthResponse:
    """Проверяет postgres, qdrant, embed, rerank, vision, llm; хоть одна неудача — `degraded`."""
    pool = ThreadPoolExecutor(max_workers=7, thread_name_prefix="health")
    try:
        built: Future[Components] = pool.submit(get_components)

        def using(check: Callable[[Components], bool]) -> Probe:
            return lambda: check(built.result(timeout=DEADLINE_S))

        probes: dict[str, Probe] = {
            "postgres": lambda: _postgres(session_factory),
            "qdrant": using(lambda c: c.store.client.get_collections() is not None),
            "embed": using(lambda c: c.embedder.ping(PROBE_TIMEOUT_S)),
            "rerank": using(lambda c: c.reranker.ping(PROBE_TIMEOUT_S)),
            "vision": using(lambda c: ping_url(c.settings.vision.url, PROBE_TIMEOUT_S)),
            "llm": using(lambda c: c.llm.ping(PROBE_TIMEOUT_S)),
        }
        futures = {name: pool.submit(_safe, name, probe) for name, probe in probes.items()}
        wait(futures.values(), timeout=DEADLINE_S)
        checks = {name: f.done() and f.result() for name, f in futures.items()}
        for name, f in futures.items():
            if not f.done():
                logger.warning("health: %s не ответил за %.1f с", name, DEADLINE_S)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return HealthResponse(status="ok" if all(checks.values()) else "degraded", checks=checks)
