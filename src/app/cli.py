"""Постановка локального корпуса в очередь: python -m app.cli seed [DIR]."""

import argparse
from pathlib import Path

from sqlalchemy import select

from app.database import make_engine, make_session_factory
from app.models import User
from app.services import DuplicateDocument, InvalidUpload, add_document, ensure_admin
from app.settings import get_app_settings
from rag.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Загрузка корпуса в очередь индексации")
    parser.add_argument("command", choices=["seed"])
    parser.add_argument("directory", nargs="?", type=Path, default=Path("data/documents"))
    args = parser.parse_args()
    if not args.directory.is_dir():
        parser.error(f"каталог не найден: {args.directory}")
    settings, app_settings = get_settings(), get_app_settings()
    engine = make_engine(app_settings.database_url)
    try:
        with make_session_factory(engine)() as session:
            ensure_admin(session, app_settings)
            user_id = session.scalars(
                select(User.id).where(User.username == app_settings.admin_username)
            ).one()
            for path in sorted(args.directory.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in settings.parsing.suffixes:
                    continue
                try:
                    with path.open("rb") as source:
                        doc = add_document(
                            session,
                            source,
                            path.name,
                            user_id,
                            settings=settings,
                            max_bytes=app_settings.max_upload_mb * 1024 * 1024,
                        )
                except (DuplicateDocument, InvalidUpload) as exc:
                    print(f"{path.name}: пропуск — {exc}")
                else:
                    print(f"{path.name}: в очереди, id={doc.id}")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
