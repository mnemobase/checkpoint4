"""Бизнес-логика: документы, ответы, история и статистика."""

import hashlib
import os
import tempfile
import time
from pathlib import Path, PurePath, PureWindowsPath
from typing import BinaryIO

from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.auth import hash_password
from app.models import Document, Query, User
from app.schemas import AskRequest, HistoryItem, HistoryPage, LatencyQuantiles, StatsResponse
from app.settings import AppSettings
from rag.config import Settings
from rag.retrieval import RAG
from rag.types import REFUSAL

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


def delete_document(session: Session, components: RAG, document: Document) -> None:
    """Удаляет чанки документа из Qdrant, строку и файл; при недоступном Qdrant строка и файл
    остаются. Строку нужно загрузить с блокировкой, чтобы worker не взял удаляемый документ."""
    if document.status == "processing":
        raise DocumentBusy(f"документ {document.id} сейчас индексируется")
    if components.store.exists():
        components.store.delete_doc(document.sha256)
    session.delete(document)
    session.commit()
    upload_path(components.settings.paths.uploads, document).unlink(missing_ok=True)


def ensure_admin(session: Session, settings: AppSettings) -> None:
    if session.scalar(select(User).where(User.username == settings.admin_username)) is None:
        session.add(
            User(
                username=settings.admin_username,
                password_hash=hash_password(settings.admin_password),
                role="admin",
            )
        )
        session.commit()


def ask(session: Session, rag: RAG, user_id: int, request: AskRequest) -> Query:
    started = time.perf_counter()
    k = request.k or rag.settings.retrieval.k
    hits = rag.search(request.question, k)
    answer = rag.answerer.answer(request.question, hits) if hits else REFUSAL
    row = Query(
        user_id=user_id,
        question=request.question,
        k=k,
        answer=answer.text,
        refused=answer.refused,
        sources=[s.model_dump(mode="json") for s in answer.sources],
        latency_ms=(time.perf_counter() - started) * 1000,
        tokens_in=answer.tokens_in,
        tokens_out=answer.tokens_out,
    )
    session.add(row)
    session.commit()
    return row


def history(session: Session, user_id: int, limit: int, offset: int) -> HistoryPage:
    rows = session.scalars(
        select(Query)
        .where(Query.user_id == user_id)
        .order_by(Query.id.desc())
        .limit(limit)
        .offset(offset)
    )
    total = (
        session.scalar(select(func.count()).select_from(Query).where(Query.user_id == user_id)) or 0
    )
    return HistoryPage(
        items=[HistoryItem.model_validate(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


def clear_history(session: Session, user_id: int) -> int:
    ids = list(session.scalars(select(Query.id).where(Query.user_id == user_id)))
    session.execute(delete(Query).where(Query.user_id == user_id))
    session.commit()
    return len(ids)


def stats(session: Session, user_id: int) -> StatsResponse:
    rows = session.execute(
        select(Query.latency_ms, Query.refused).where(Query.user_id == user_id)
    ).all()
    values = sorted(row.latency_ms for row in rows)

    def percentile(q: float) -> float:
        if not values:
            return 0.0
        position = (len(values) - 1) * q
        left = int(position)
        return values[left] + (values[min(left + 1, len(values) - 1)] - values[left]) * (
            position - left
        )

    return StatsResponse(
        total=len(rows),
        refused=sum(row.refused for row in rows),
        latency_ms=LatencyQuantiles(p50=percentile(0.5), p90=percentile(0.9), p99=percentile(0.99)),
    )
