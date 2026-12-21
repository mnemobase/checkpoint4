"""Документы: приём файла (потоком, с sha256 и лимитом размера), очередь, удаление."""

import hashlib
import os
import tempfile
from pathlib import Path, PurePath, PureWindowsPath
from typing import BinaryIO

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import Document
from rag.components import Components
from rag.config import Settings

_CHUNK = 1024 * 1024
_MAX_NAME = 255  # длина колонки documents.filename


class InvalidUpload(ValueError):
    """Файл не принят: нет имени, неподдерживаемое расширение или пустое содержимое."""


class UploadTooLarge(ValueError):
    """Файл больше допустимого размера."""


class DuplicateDocument(Exception):
    """Документ с тем же sha256 уже загружен."""

    def __init__(self, document_id: int) -> None:
        self.document_id = document_id
        super().__init__(f"документ уже загружен: id={document_id}")


class DocumentBusy(Exception):
    """Документ сейчас индексируется worker'ом."""


def _client_filename(name: str | None) -> str:
    """Имя файла без каталогов клиента (разделители `/` и `\\`)."""
    base = PureWindowsPath(name or "").name.strip()
    if not base:
        raise InvalidUpload("не указано имя файла")
    if len(base) > _MAX_NAME:
        raise InvalidUpload(f"имя файла длиннее {_MAX_NAME} символов")
    return base


def upload_path(uploads: Path, document: Document) -> Path:
    """Файл документа в каталоге загрузок: `<sha256><расширение>`."""
    return uploads / f"{document.sha256}{PurePath(document.filename).suffix.lower()}"


def _receive(src: BinaryIO, uploads: Path, max_bytes: int | None) -> tuple[Path, str]:
    """Копирует поток во временный файл в `uploads`, считая sha256 и размер; при ошибке файл
    удаляется."""
    uploads.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    fd, name = tempfile.mkstemp(dir=uploads, suffix=".part")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as out:
            while chunk := src.read(_CHUNK):
                size += len(chunk)
                if max_bytes is not None and size > max_bytes:
                    raise UploadTooLarge(f"файл больше {max_bytes // (1024 * 1024)} МБ")
                digest.update(chunk)
                out.write(chunk)
        if size == 0:
            raise InvalidUpload("файл пустой")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp, digest.hexdigest()


def add_document(
    session: Session,
    src: BinaryIO,
    filename: str | None,
    user_id: int,
    *,
    settings: Settings,
    max_bytes: int | None,
) -> Document:
    """Сохраняет файл как `uploads/<sha256><ext>` и ставит документ в очередь (pending).

    Дубликат определяется уникальным sha256 в БД (без гонки между параллельными загрузками):
    файл переносится на место только после того, как строка вставлена."""
    name = _client_filename(filename)
    allowed = settings.parsing.suffixes
    if PurePath(name).suffix.lower() not in allowed:
        raise InvalidUpload(
            f"расширение не поддерживается; допустимы: {', '.join(sorted(allowed))}"
        )
    uploads = settings.paths.uploads
    tmp, sha = _receive(src, uploads, max_bytes)
    doc = Document(filename=name, sha256=sha, status="pending", uploaded_by=user_id)
    final = upload_path(uploads, doc)
    moved = False
    try:
        session.add(doc)
        try:
            session.flush()
        except IntegrityError:
            session.rollback()
            existing = session.scalar(select(Document).where(Document.sha256 == sha))
            if existing is None:
                raise
            raise DuplicateDocument(existing.id) from None
        os.replace(tmp, final)
        moved = True
        session.commit()
    except BaseException:
        tmp.unlink(missing_ok=True)
        if moved:  # строка не сохранилась — файл ничей
            final.unlink(missing_ok=True)
        raise
    session.refresh(doc)
    return doc


def delete_document(session: Session, components: Components, document: Document) -> None:
    """Удаляет чанки документа из Qdrant, строку и файл; при недоступном Qdrant строка и файл
    остаются. Строку нужно загрузить с блокировкой, чтобы worker не взял удаляемый документ."""
    if document.status == "processing":
        raise DocumentBusy(f"документ {document.id} сейчас индексируется")
    if components.store.exists():
        components.store.delete_doc(document.sha256)
    session.delete(document)
    session.commit()
    upload_path(components.settings.paths.uploads, document).unlink(missing_ok=True)
