"""Загрузка документов в общий корпус, список, статус и удаление."""

from typing import Annotated, Any

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from fastapi.responses import JSONResponse

from app.db.models import Document
from app.db.repositories import paginate
from app.deps import (
    AdminUser,
    AppSettingsDep,
    ComponentsDep,
    CurrentUser,
    SessionDep,
    SettingsDep,
    or_404,
)
from app.schemas.documents import DocumentOut, DocumentPage, DocumentStatus, DuplicateOut
from app.services import documents as service

router = APIRouter(prefix="/documents", tags=["documents"])

_NOT_FOUND = "Документ не найден"
_UPLOAD_ERRORS: dict[int | str, dict[str, Any]] = {
    400: {"description": "Нет имени, неподдерживаемое расширение или пустой файл"},
    409: {"model": DuplicateOut, "description": "Файл с тем же содержимым уже загружен"},
    413: {"description": "Файл больше max_upload_mb"},
}


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=DocumentOut,
    responses=_UPLOAD_ERRORS,
)
def upload(
    file: Annotated[UploadFile, File(description="Документ (pdf, docx, pptx, html, md, txt)")],
    user: CurrentUser,
    session: SessionDep,
    app_settings: AppSettingsDep,
    settings: SettingsDep,
) -> Document | JSONResponse:
    """Принимает файл и ставит его в очередь на индексацию (статус pending)."""
    try:
        return service.add_document(
            session,
            file.file,
            file.filename,
            user.id,
            settings=settings,
            max_bytes=app_settings.max_upload_mb * 1024 * 1024,
        )
    except service.InvalidUpload as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
    except service.UploadTooLarge as exc:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, str(exc)) from None
    except service.DuplicateDocument as exc:
        body = DuplicateOut(detail="Такой файл уже загружен", document_id=exc.document_id)
        return JSONResponse(status_code=status.HTTP_409_CONFLICT, content=body.model_dump())


@router.get("", response_model=DocumentPage)
def list_documents(
    _user: CurrentUser,
    session: SessionDep,
    status_: Annotated[DocumentStatus | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    """Документы общего корпуса (новые первыми) с фильтром по статусу."""
    conds = [] if status_ is None else [Document.status == status_]
    return paginate(session, Document, conds, limit, offset)


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(
    document_id: int,
    _user: CurrentUser,
    session: SessionDep,
) -> Document:
    """Документ и статус его индексации."""
    return or_404(session.get(Document, document_id), _NOT_FOUND)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={
        409: {"description": "Документ сейчас индексируется"},
        503: {"description": "Qdrant недоступен; документ не удалён"},
    },
)
def delete_document(
    document_id: int,
    _admin: AdminUser,
    session: SessionDep,
    components: ComponentsDep,
) -> None:
    """Удаляет документ, его чанки из индекса и файл (только администратор)."""
    # блокировка строки до конца транзакции: worker берёт очередь со SKIP LOCKED и пропустит её
    doc = or_404(session.get(Document, document_id, with_for_update=True), _NOT_FOUND)
    try:
        service.delete_document(session, components, doc)
    except service.DocumentBusy as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
