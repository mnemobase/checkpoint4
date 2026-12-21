"""Фабрика FastAPI-приложения."""

import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.api import ask, auth, documents, experiments, history, info
from app.core.security import hash_password
from app.core.settings import AppSettings, get_app_settings
from app.db.models import User
from app.db.session import make_engine, make_session_factory
from app.services.runs_sync import sync_runs
from rag.components import Components
from rag.config import get_settings
from rag.errors import DependencyUnavailable

logger = logging.getLogger(__name__)


def ensure_admin(session: Session, settings: AppSettings) -> None:
    """Создаёт администратора из настроек, если пользователя с таким именем ещё нет."""
    exists = session.scalar(select(User).where(User.username == settings.admin_username))
    if exists is None:
        session.add(
            User(
                username=settings.admin_username,
                password_hash=hash_password(settings.admin_password),
                role="admin",
            )
        )
        session.commit()


def _sync_runs(factory: sessionmaker[Session], components: Components | None) -> None:
    """Импорт прогонов из runs/ при старте; сбой логируется и не мешает запуску API."""
    try:
        runs = (components.settings if components is not None else get_settings()).paths.runs
        with factory() as session:
            added = sync_runs(session, runs)
        if added:
            logger.info("импортировано прогонов из %s: %d", runs, added)
    except Exception:
        logger.exception("не удалось импортировать прогоны экспериментов")


def create_app(
    settings: AppSettings | None = None,
    components: Components | None = None,
    session_factory: sessionmaker[Session] | None = None,
) -> FastAPI:
    settings = settings or get_app_settings()
    factory = session_factory or make_session_factory(make_engine(settings.database_url))

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        with factory() as session:
            ensure_admin(session, settings)
        _sync_runs(factory, components)
        yield

    app = FastAPI(title="RAG service", lifespan=lifespan)
    app.state.settings = settings
    app.state.components = components
    app.state.components_lock = threading.Lock()
    app.state.session_factory = factory

    @app.exception_handler(DependencyUnavailable)
    async def dependency_unavailable(request: Request, exc: DependencyUnavailable) -> JSONResponse:
        logger.warning(
            "%s %s: недоступен %s: %s", request.method, request.url.path, exc.dependency, exc
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": f"недоступен сервис: {exc.dependency}"},
        )

    for module in (info, auth, ask, history, documents, experiments):
        app.include_router(module.router)
    return app
