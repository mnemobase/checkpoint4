"""Пароли (argon2) и JWT-токены (HS256)."""

from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from jwt.types import Options

from app.core.settings import AppSettings

_ALGORITHM = "HS256"
_hasher = PasswordHasher()


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except (VerificationError, InvalidHashError):
        return False


def create_token(user_id: int, role: str, settings: AppSettings) -> str:
    exp = datetime.now(UTC) + timedelta(minutes=settings.jwt_expire_minutes)
    payload = {"sub": str(user_id), "role": role, "exp": exp}
    return jwt.encode(payload, settings.jwt_secret, algorithm=_ALGORITHM)


def token_user_id(token: str, settings: AppSettings) -> int:
    """Id пользователя; `jwt.InvalidTokenError` или `ValueError` — токен битый или просрочен."""
    options: Options = {"require": ["exp", "sub", "role"]}
    payload = jwt.decode(token, settings.jwt_secret, algorithms=[_ALGORITHM], options=options)
    return int(payload["sub"])
