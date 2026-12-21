"""Регистрация и выдача токенов."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.core.security import create_token, hash_password, verify_password
from app.db.models import User
from app.deps import AppSettingsDep, SessionDep
from app.schemas.auth import RegisterIn, Token, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", status_code=status.HTTP_201_CREATED, response_model=UserOut)
def register(body: RegisterIn, session: SessionDep) -> User:
    taken = HTTPException(status.HTTP_409_CONFLICT, "Имя пользователя уже занято")
    if session.scalar(select(User).where(User.username == body.username)) is not None:
        raise taken
    user = User(username=body.username, password_hash=hash_password(body.password), role="user")
    session.add(user)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise taken from None
    return user


@router.post("/token", response_model=Token)
def login(
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
    session: SessionDep,
    settings: AppSettingsDep,
) -> Token:
    user = session.scalar(select(User).where(User.username == form.username))
    if user is None or not verify_password(form.password, user.password_hash):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Неверное имя пользователя или пароль",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return Token(access_token=create_token(user.id, user.role, settings))
