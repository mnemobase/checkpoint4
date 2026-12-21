"""CLI сервиса: `python -m app.cli seed [DIR]` — постановка корпуса в очередь worker'а."""

from pathlib import Path
from typing import Annotated

import typer
from sqlalchemy import select

from app.core.settings import get_app_settings
from app.db.models import User
from app.db.session import make_engine, make_session_factory
from app.main import ensure_admin
from app.services.documents import DuplicateDocument, InvalidUpload, add_document
from rag.config import get_settings

app = typer.Typer(help="Командная строка FastAPI-сервиса", no_args_is_help=True)


@app.callback()
def _main() -> None:
    """Командная строка FastAPI-сервиса."""


@app.command()
def seed(
    directory: Annotated[Path, typer.Argument(help="Каталог с документами")] = Path(
        "data/documents"
    ),
) -> None:
    """Ставит файлы каталога в очередь worker'а (pending) от имени администратора.

    Файлы копируются в uploads; уже загруженное содержимое (тот же sha256) пропускается."""
    if not directory.is_dir():
        raise typer.BadParameter(f"каталог не найден: {directory}")
    settings = get_settings()
    app_settings = get_app_settings()
    engine = make_engine(app_settings.database_url)
    added = 0
    try:
        with make_session_factory(engine)() as session:
            ensure_admin(session, app_settings)
            admin_id = session.scalars(
                select(User.id).where(User.username == app_settings.admin_username)
            ).one()
            for path in sorted(p for p in directory.rglob("*") if p.is_file()):
                try:
                    with path.open("rb") as src:
                        doc = add_document(
                            session,
                            src,
                            path.name,
                            admin_id,
                            settings=settings,
                            max_bytes=None,
                        )
                except DuplicateDocument as exc:
                    typer.echo(f"{path.name}: пропущен — уже загружен (id={exc.document_id})")
                    continue
                except InvalidUpload as exc:
                    typer.echo(f"{path.name}: пропущен — {exc}", err=True)
                    continue
                added += 1
                typer.echo(f"{path.name}: в очереди (id={doc.id})")
    finally:
        engine.dispose()
    typer.echo(f"Готово: добавлено {added}")


if __name__ == "__main__":
    app()
