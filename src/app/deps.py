"""Зависимости FastAPI: сессия БД, компоненты RAG, текущий пользователь; ответ 404."""

import logging
from collections.abc import Callable, Iterator
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session, sessionmaker

from app.core.security import token_user_id
from app.core.settings import AppSettings
from app.db.models import User
from rag.components import Components, build_components
from rag.config import Settings, get_settings
from rag.errors import DependencyUnavailable

logger = logging.getLogger(__name__)
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")


def _app_settings(request: Request) -> AppSettings:
    return request.app.state.settings


def _session_factory(request: Request) -> sessionmaker[Session]:
    return request.app.state.session_factory


def _session(request: Request) -> Iterator[Session]:
    with request.app.state.session_factory() as session:
        yield session


def get_components(request: Request) -> Components:
    """Компоненты RAG собираются один раз при первом обращении; любая ошибка сборки —
    `DependencyUnavailable` (→ 503), следующий запрос повторит её."""
    state = request.app.state
    with state.components_lock:
        if state.components is None:
            try:
                state.components = build_components(get_settings())
            except DependencyUnavailable:
                raise
            except Exception as exc:
                logger.exception("не удалось собрать компоненты RAG")
                raise DependencyUnavailable("rag", f"компоненты RAG не собраны: {exc}") from exc
    return state.components


def _components_for(request: Request) -> Callable[[str], Components]:
    """Сборщик компонентов для коллекции: уже собранные, если коллекция та же, иначе новые."""
    state = request.app.state

    def build(collection: str) -> Components:
        current: Components | None = state.components
        if current is not None and current.store.collection == collection:
            return current
        return build_components(get_settings(), collection=collection)

    return build


def _rag_settings(request: Request) -> Settings:
    """Настройки RAG: из собранных компонентов, иначе из config.yaml (без обращения к Qdrant)."""
    components: Components | None = request.app.state.components
    return components.settings if components is not None else get_settings()


AppSettingsDep = Annotated[AppSettings, Depends(_app_settings)]
SessionFactoryDep = Annotated[sessionmaker[Session], Depends(_session_factory)]
SessionDep = Annotated[Session, Depends(_session)]
ComponentsDep = Annotated[Components, Depends(get_components)]
ComponentsForDep = Annotated[Callable[[str], Components], Depends(_components_for)]
SettingsDep = Annotated[Settings, Depends(_rag_settings)]


def _current_user(
    token: Annotated[str, Depends(oauth2_scheme)], session: SessionDep, settings: AppSettingsDep
) -> User:
    try:
        user = session.get(User, token_user_id(token, settings))
    except (jwt.InvalidTokenError, ValueError):
        user = None
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Недействительный или просроченный токен",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


CurrentUser = Annotated[User, Depends(_current_user)]


def require_admin(user: CurrentUser) -> User:
    if user.role != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Нужны права администратора")
    return user


AdminUser = Annotated[User, Depends(require_admin)]


def or_404[T](obj: T | None, detail: str) -> T:
    """Найденный объект; `None` — HTTP 404 с текстом `detail`."""
    if obj is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail)
    return obj
