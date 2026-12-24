"""Регистрация и выдача JWT, совместимая с Authorize в Swagger."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.auth import create_token, hash_password, verify_password
from app.deps import AppSettingsDep, SessionDep
from app.models import User
from app.schemas import RegisterIn, Token, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=UserOut, status_code=201)
def register(body: RegisterIn, session: SessionDep) -> User:
    user = User(username=body.username, password_hash=hash_password(body.password), role="user")
    session.add(user)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(409, "Имя пользователя уже занято") from None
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
            401, "Неверное имя пользователя или пароль", headers={"WWW-Authenticate": "Bearer"}
        )
    return Token(access_token=create_token(user.id, user.role, settings))
