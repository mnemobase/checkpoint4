"""Зависимости FastAPI: настройки, сессия SQLAlchemy, RAG и JWT."""

from collections.abc import Iterator
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.auth import token_user_id
from app.models import User
from app.settings import AppSettings
from rag.config import Settings
from rag.retrieval import RAG


def get_app_settings(request: Request) -> AppSettings:
    return request.app.state.settings


def get_settings(request: Request) -> Settings:
    return request.app.state.rag_settings


def get_session(request: Request) -> Iterator[Session]:
    with request.app.state.session_factory() as session:
        yield session


def get_rag(request: Request) -> RAG:
    state = request.app.state
    with state.rag_lock:
        if state.rag is None:
            state.rag = RAG(state.rag_settings)
    return state.rag


AppSettingsDep = Annotated[AppSettings, Depends(get_app_settings)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
SessionDep = Annotated[Session, Depends(get_session)]
RAGDep = Annotated[RAG, Depends(get_rag)]
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")


def current_user(
    token: Annotated[str, Depends(oauth2_scheme)], session: SessionDep, settings: AppSettingsDep
) -> User:
    try:
        user = session.get(User, token_user_id(token, settings))
    except (jwt.InvalidTokenError, ValueError):
        user = None
    if user is None:
        raise HTTPException(
            401, "Недействительный или просроченный токен", headers={"WWW-Authenticate": "Bearer"}
        )
    return user


CurrentUser = Annotated[User, Depends(current_user)]


def require_admin(user: CurrentUser) -> User:
    if user.role != "admin":
        raise HTTPException(403, "Нужны права администратора")
    return user


AdminUser = Annotated[User, Depends(require_admin)]


def or_404[T](obj: T | None, detail: str) -> T:
    if obj is None:
        raise HTTPException(404, detail)
    return obj
