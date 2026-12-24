"""Загрузка документов, очередь индексации и статусы."""

from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from sqlalchemy import func, select

from app import services
from app.deps import AdminUser, AppSettingsDep, CurrentUser, RAGDep, SessionDep, SettingsDep, or_404
from app.models import Document
from app.schemas import DocumentOut, DocumentPage

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "",
    response_model=DocumentOut,
    status_code=201,
    responses={
        400: {"description": "Пустой файл или неверное расширение"},
        409: {"description": "Дубликат"},
        413: {"description": "Файл слишком большой"},
    },
)
def upload(
    file: Annotated[UploadFile, File()],
    user: CurrentUser,
    session: SessionDep,
    app_settings: AppSettingsDep,
    settings: SettingsDep,
) -> Document | JSONResponse:
    """Принимает файл в очередь. Готовность проверяется GET /documents/{id}."""
    try:
        return services.add_document(
            session,
            file.file,
            file.filename,
            user.id,
            settings=settings,
            max_bytes=app_settings.max_upload_mb * 1024 * 1024,
        )
    except services.InvalidUpload as exc:
        raise HTTPException(400, str(exc)) from None
    except services.UploadTooLarge as exc:
        raise HTTPException(413, str(exc)) from None
    except services.DuplicateDocument as exc:
        return JSONResponse(
            status_code=409,
            content={"detail": "Такой файл уже загружен", "document_id": exc.document_id},
        )


@router.get("", response_model=DocumentPage)
def documents(
    _user: CurrentUser,
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentPage:
    rows = session.scalars(
        select(Document).order_by(Document.id.desc()).limit(limit).offset(offset)
    )
    total = session.scalar(select(func.count()).select_from(Document)) or 0
    return DocumentPage(
        items=[DocumentOut.model_validate(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{document_id}", response_model=DocumentOut)
def document(document_id: int, _user: CurrentUser, session: SessionDep) -> Document:
    return or_404(session.get(Document, document_id), "Документ не найден")


@router.delete(
    "/{document_id}",
    status_code=204,
    responses={
        403: {"description": "Нужен администратор"},
        404: {"description": "Документ не найден"},
        409: {"description": "Документ индексируется"},
    },
)
def delete_document(document_id: int, _admin: AdminUser, session: SessionDep, rag: RAGDep) -> None:
    doc = or_404(session.get(Document, document_id, with_for_update=True), "Документ не найден")
    try:
        services.delete_document(session, rag, doc)
    except services.DocumentBusy as exc:
        raise HTTPException(409, str(exc)) from None
