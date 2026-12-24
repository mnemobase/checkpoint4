"""Настройки FastAPI-сервиса: только переменные окружения (секреты — через .env)."""

import os
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


def database_url_from_env() -> str:
    """DATABASE_URL или URL из POSTGRES_PASSWORD, POSTGRES_HOST и POSTGRES_PORT."""
    load_dotenv()
    if url := os.environ.get("DATABASE_URL"):
        return url
    password = os.environ.get("POSTGRES_PASSWORD")
    if not password:
        raise ValueError("Не задан ни DATABASE_URL, ни POSTGRES_PASSWORD: нечем собрать URL базы.")
    return URL.create(
        "postgresql+psycopg",
        username="rag",
        password=password,
        host=os.environ.get("POSTGRES_HOST") or "localhost",
        port=int(os.environ.get("POSTGRES_PORT") or 5432),
        database="rag",
    ).render_as_string(hide_password=False)


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    database_url: str = Field(default_factory=database_url_from_env)
    # короткий секрет подписи JWT подбирается перебором; длина — как у `openssl rand -hex 32`
    jwt_secret: str = Field(min_length=32)
    jwt_expire_minutes: int = 60
    admin_username: str = Field(min_length=1)
    admin_password: str = Field(min_length=8)
    max_upload_mb: int = 50

    def __init__(self, **values: Any) -> None:
        load_dotenv()
        super().__init__(**values)


@lru_cache
def get_app_settings() -> AppSettings:
    return AppSettings()  # type: ignore[call-arg]
