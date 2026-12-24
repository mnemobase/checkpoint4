"""Фабрика FastAPI; миграции выполняются entrypoint перед запуском."""

import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session, sessionmaker

from app.database import make_engine, make_session_factory
from app.routes import auth, documents, info, queries
from app.services import ensure_admin
from app.settings import AppSettings, get_app_settings
from rag.config import Settings, get_settings
from rag.errors import DependencyUnavailable
from rag.retrieval import RAG


def create_app(
    settings: AppSettings | None = None,
    rag: RAG | None = None,
    session_factory: sessionmaker[Session] | None = None,
    rag_settings: Settings | None = None,
) -> FastAPI:
    settings = settings or get_app_settings()
    engine = None
    if session_factory is None:
        engine = make_engine(settings.database_url)
        session_factory = make_session_factory(engine)
    factory = session_factory

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        with factory() as session:
            ensure_admin(session, settings)
        try:
            yield
        finally:
            if app.state.rag is not None:
                app.state.rag.close()
            if engine is not None:
                engine.dispose()

    app = FastAPI(title="RAG service", lifespan=lifespan)
    app.state.settings = settings
    app.state.rag_settings = rag_settings or get_settings()
    app.state.session_factory = factory
    app.state.rag = rag
    app.state.rag_lock = threading.Lock()

    @app.exception_handler(DependencyUnavailable)
    async def unavailable(request: Request, exc: DependencyUnavailable) -> JSONResponse:
        logging.getLogger(__name__).warning("%s: %s", request.url.path, exc)
        return JSONResponse(
            status_code=503, content={"detail": f"недоступен сервис: {exc.dependency}"}
        )

    for router in (info.router, auth.router, documents.router, queries.router):
        app.include_router(router)
    return app
