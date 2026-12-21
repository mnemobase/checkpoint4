"""Описание сервиса и проверка готовности зависимостей (без авторизации)."""

from fastapi import APIRouter, Request, Response, status

from app.deps import SessionFactoryDep, SettingsDep, get_components
from app.schemas.info import HealthResponse, InfoResponse
from app.services.health import check_health
from app.services.info import build_info

router = APIRouter(tags=["info"])


@router.get("/info", response_model=InfoResponse)
def info(settings: SettingsDep) -> InfoResponse:
    """Назначение сервиса, модели, режимы поиска и версия датасета."""
    return build_info(settings)


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse, "description": "Часть зависимостей не отвечает"}},
)
def health(
    request: Request,
    response: Response,
    factory: SessionFactoryDep,
) -> HealthResponse:
    """Готовность postgres, qdrant, embed, rerank, vision, llm: 200 — все отвечают, иначе 503."""
    result = check_health(factory, lambda: get_components(request))
    if result.status != "ok":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return result
