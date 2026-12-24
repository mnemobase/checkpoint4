"""Описание сервиса и проверка его зависимостей."""

from collections.abc import Callable

from fastapi import APIRouter, Response
from sqlalchemy import text

from app.deps import RAGDep, SessionDep, SettingsDep
from app.schemas import HealthChecks, HealthResponse, InfoResponse, ModelsInfo
from rag.clients import ping_url

router = APIRouter(tags=["info"])


@router.get("/info", response_model=InfoResponse)
def info(settings: SettingsDep) -> InfoResponse:
    return InfoResponse(
        models=ModelsInfo(
            llm=settings.llm.model,
            embedder=settings.embedder.model,
            reranker=settings.rerank.model,
            vision=settings.vision.model if settings.vision.enabled else None,
            ocr=settings.parsing.ocr,
        )
    )


@router.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
def health(
    response: Response, session: SessionDep, settings: SettingsDep, rag: RAGDep
) -> HealthResponse:
    def available(probe: Callable[[], object]) -> bool:
        try:
            return bool(probe())
        except Exception:
            return False

    checks = HealthChecks(
        database=available(lambda: session.execute(text("SELECT 1")).scalar()),
        qdrant=available(lambda: rag.store.client.get_collections()),
        embed=ping_url(settings.embedder.url),
        rerank=ping_url(settings.rerank.url),
        vision=not settings.vision.enabled or ping_url(settings.vision.url),
    )
    ok = all(checks.model_dump().values())
    if not ok:
        response.status_code = 503
    return HealthResponse(status="ok" if ok else "degraded", checks=checks)
