"""Движок и фабрика сессий SQLAlchemy."""

from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker


def make_engine(url: str) -> Engine:
    engine = create_engine(url)
    if engine.dialect.name == "sqlite":
        # В SQLite внешние ключи (и ON DELETE CASCADE) работают только при PRAGMA.
        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_conn: Any, _record: Any) -> None:
            dbapi_conn.execute("PRAGMA foreign_keys=ON")
            # Встроенный lower() в SQLite не понимает кириллицу, нужен для поиска по тексту.
            dbapi_conn.create_function("lower", 1, lambda v: v.lower() if v else v)

    return engine


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
