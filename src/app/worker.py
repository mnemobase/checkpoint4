"""Фоновый worker: забирает документы из очереди (таблица documents) и индексирует в Qdrant.

Рассчитан на один экземпляр: при старте и после сбоя документы в processing считаются брошенными
и возвращаются в очередь — второй worker вернул бы документ, который ещё индексирует первый.
"""

import logging
import signal
import threading
from types import FrameType

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from app.database import make_engine, make_session_factory
from app.models import Document
from app.services import upload_path
from app.settings import database_url_from_env
from rag.clients import ping_url
from rag.config import Settings, get_settings
from rag.errors import DependencyUnavailable
from rag.indexing import index_file
from rag.retrieval import RAG

logger = logging.getLogger(__name__)
POLL_S = 2.0
DEPENDENCY_PAUSE_S = 10.0
VISION_PING_S = 2.0
NO_TEXT = "в документе не найден текст"
_MAX_ERROR = 500


def run_once(session_factory: sessionmaker[Session], components: RAG, settings: Settings) -> bool:
    """Индексирует один документ из очереди. Возвращает, был ли документ в очереди.

    Временный сбой зависимости (`DependencyUnavailable`) возвращает документ в очередь и
    пробрасывается, любая другая ошибка — статус failed."""
    with session_factory() as session:
        doc = claim_next_document(session)
        if doc is None:
            return False
        logger.info("индексация документа %s (%s)", doc.id, doc.filename)
        try:
            # без VLM Docling дал бы пустые описания картинок — разбор отложить, а не провалить
            if settings.vision.enabled and not ping_url(settings.vision.url, VISION_PING_S):
                raise DependencyUnavailable("vision", "VLM-сервер не отвечает")
            result = index_file(
                upload_path(settings.paths.uploads, doc), components, source_file=doc.filename
            )
        except DependencyUnavailable:
            doc.status, doc.error = "pending", None
            session.commit()
            raise
        except Exception as exc:
            logger.exception("документ %s (%s) не проиндексирован", doc.id, doc.filename)
            doc.status, doc.error = "failed", (str(exc) or type(exc).__name__)[:_MAX_ERROR]
        else:
            doc.n_pages, doc.n_chunks = result.n_pages, result.n_chunks
            doc.parse_seconds = result.seconds
            if result.n_chunks == 0:
                logger.warning("документ %s (%s): текст не найден", doc.id, doc.filename)
                doc.status, doc.error = "failed", NO_TEXT
            else:
                doc.status, doc.error = "ready", None
                logger.info(
                    "документ %s готов: чанков %s, страниц %s, %.1f с",
                    doc.id,
                    result.n_chunks,
                    result.n_pages,
                    result.seconds,
                )
        session.commit()
        return True


def serve(
    session_factory: sessionmaker[Session],
    settings: Settings,
    stop: threading.Event,
    poll_s: float = POLL_S,
    dependency_pause_s: float = DEPENDENCY_PAUSE_S,
) -> None:
    """Цикл worker'а до `stop`: сбои логируются, цикл продолжается после паузы. Документы в
    processing возвращаются в очередь при старте и после каждого сбоя."""
    components: RAG | None = None
    requeued = False
    try:
        while not stop.is_set():
            pause = 0.0
            try:
                if not requeued:
                    with session_factory() as session:
                        if n := requeue_processing(session):
                            logger.info("возвращено в очередь документов: %s", n)
                    requeued = True
                if components is None:
                    components = RAG(settings)
                if not run_once(session_factory, components, settings):
                    pause = poll_s
            except DependencyUnavailable as exc:
                logger.warning(
                    "недоступен %s: %s; повтор через %.0f с",
                    exc.dependency,
                    exc,
                    dependency_pause_s,
                )
                requeued, pause = False, dependency_pause_s
            except Exception:
                logger.exception("сбой worker'а; повтор через %.0f с", poll_s)
                requeued, pause = False, poll_s
            if pause:
                stop.wait(pause)
    finally:
        if components is not None:
            components.close()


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
    rows = list(s.scalars(select(Document.id).where(Document.status == "processing")))
    s.execute(stmt)
    s.commit()
    return len(rows)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    stop = threading.Event()

    def _on_sigterm(signum: int, _frame: FrameType | None) -> None:
        logger.info("получен сигнал %s, worker завершается", signum)
        stop.set()

    signal.signal(signal.SIGTERM, _on_sigterm)
    engine = make_engine(database_url_from_env())
    logger.info("worker запущен")
    try:
        serve(make_session_factory(engine), get_settings(), stop)
    except KeyboardInterrupt:
        logger.info("прервано, worker завершается")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
