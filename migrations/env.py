"""Окружение Alembic: URL из `-x url=...`, переменной DATABASE_URL или AppSettings."""

from alembic import context
from sqlalchemy import create_engine

from app.core.settings import database_url_from_env
from app.db.base import Base
from app.db.models import Document, Experiment, ExperimentMetric, Query, User  # noqa: F401

target_metadata = Base.metadata


def _url() -> str:
    x_args = context.get_x_argument(as_dictionary=True)
    if "url" in x_args:
        return x_args["url"]
    return database_url_from_env()


def run_migrations_offline() -> None:
    context.configure(url=_url(), target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(_url())
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
