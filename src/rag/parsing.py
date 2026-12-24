"""Разбор файлов Docling в DoclingDocument с кэшем на диске и VLM-описанием картинок.

Описание картинки попадает в `PictureItem.meta.description`, а чанкер выводит его в текст чанка —
так содержимое схем и графиков ищется. Ключ кэша учитывает файл, настройки разбора/vision и версию Docling.
"""

import hashlib
import logging
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import pypdfium2
from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import (
    ConvertPipelineOptions,
    PdfPipelineOptions,
    PictureDescriptionApiOptions,
)
from docling.document_converter import (
    DocumentConverter,
    FormatOption,
    PdfFormatOption,
    PowerpointFormatOption,
    WordFormatOption,
)
from docling_core.types.doc import DoclingDocument, ImageRefMode

from rag.config import ParsingSettings, Settings, VisionSettings

_log = logging.getLogger(__name__)
_CONVERTERS: dict[str, DocumentConverter] = {}


class ParseError(RuntimeError):
    """Docling не разобрал файл (или VLM не описал картинки)."""

    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(f"{path.name}: {reason}")


def file_sha256(path: Path) -> str:
    """sha256 содержимого файла (hex): id документа и ключ кэша разбора."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def parse_file(path: Path, settings: Settings) -> DoclingDocument:
    """Разбирает файл в DoclingDocument; результат кэшируется в `paths.parsed`."""
    options = (
        settings.parsing.model_dump_json() + settings.vision.model_dump_json() + version("docling")
    )
    fingerprint = hashlib.sha256(options.encode()).hexdigest()[:16]
    cache = settings.paths.parsed / f"{file_sha256(path)}-{fingerprint}.json"
    if cache.exists():
        return DoclingDocument.load_from_json(cache)
    doc = _convert(path, settings)
    if settings.vision.enabled:
        _check_descriptions(doc, path, settings.vision)
    cache.parent.mkdir(parents=True, exist_ok=True)
    # атомарная запись: оборванный разбор не оставит битый кэш
    temporary = cache.with_name(f".{cache.name}.{uuid4().hex}.tmp")
    try:
        doc.save_as_json(temporary, image_mode=ImageRefMode.PLACEHOLDER, ensure_ascii=False)
        temporary.replace(cache)
    finally:
        temporary.unlink(missing_ok=True)
    return doc


def _convert(path: Path, settings: Settings) -> DoclingDocument:
    """Разбор Docling. PDF длиннее `parsing.page_window` страниц разбирается окнами: пик памяти
    определяется окном, а не всем документом."""
    try:
        converter = _converter(settings.parsing, settings.vision)
        pages = _pdf_pages(path)
        window = settings.parsing.page_window
        if pages is None or pages <= window:
            return _checked(converter.convert(path, raises_on_error=False), path)
        parts = []
        for start in range(1, pages + 1, window):
            end = min(start + window - 1, pages)
            result = converter.convert(path, raises_on_error=False, page_range=(start, end))
            parts.append(_checked(result, path))
            _log.info("разобраны страницы %s-%s из %s: %s", start, end, pages, path.name)
        doc = DoclingDocument.concatenate(parts)
        doc.origin = parts[0].origin  # concatenate не переносит сведения об исходном файле
        return doc
    except ParseError:
        raise
    except Exception as exc:  # Docling и pdfium бросают разные типы на битых файлах
        raise ParseError(path, f"{type(exc).__name__}: {exc}") from exc


def _checked(result: ConversionResult, path: Path) -> DoclingDocument:
    if result.status in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
        return result.document
    details = "; ".join(e.error_message for e in result.errors)[:500]
    raise ParseError(path, f"Docling не смог разобрать файл ({result.status.value}) {details}")


def _converter(parsing: ParsingSettings, vision: VisionSettings) -> DocumentConverter:
    """`DocumentConverter` для PDF (и DOCX/PPTX при vision), один на набор настроек."""
    key = f"{parsing.ocr}|{vision.model_dump_json() if vision.enabled else ''}"
    if key not in _CONVERTERS:
        pdf = PdfPipelineOptions(
            do_ocr=parsing.ocr,
            # пачки по 4 страницы поднимают пик памяти моделей без выигрыша во времени на CPU
            ocr_batch_size=1,
            layout_batch_size=1,
            table_batch_size=1,
        )
        formats: dict[InputFormat, FormatOption] = {
            InputFormat.PDF: PdfFormatOption(pipeline_options=pdf)
        }
        if vision.enabled:
            _describe_pictures(pdf, vision)
            office = ConvertPipelineOptions()
            _describe_pictures(office, vision)
            formats[InputFormat.DOCX] = WordFormatOption(pipeline_options=office)
            formats[InputFormat.PPTX] = PowerpointFormatOption(pipeline_options=office)
        _CONVERTERS[key] = DocumentConverter(format_options=formats)
    return _CONVERTERS[key]


def _describe_pictures(options: ConvertPipelineOptions, vision: VisionSettings) -> None:
    """Включает описание картинок VLM-сервером (кроме меньших `vision.min_area` доли страницы)."""
    options.enable_remote_services = True  # иначе Docling запрещает вызовы API
    options.do_picture_description = True
    options.picture_description_options = PictureDescriptionApiOptions(
        url=f"{vision.url}/chat/completions",  # type: ignore[arg-type]  # pydantic: str → AnyUrl
        params={"model": vision.model, "max_tokens": vision.max_tokens, **vision.params},
        prompt=vision.prompt,
        timeout=vision.timeout_s,
        concurrency=vision.concurrency,
        picture_area_threshold=vision.min_area,
    )


def _check_descriptions(doc: DoclingDocument, path: Path, vision: VisionSettings) -> None:
    """Docling глотает ошибки API описания и оставляет пустой текст; такой разбор — ошибка, а не
    документ с молча потерянными картинками."""
    empty = [
        p for p in doc.pictures if p.meta and p.meta.description and not p.meta.description.text
    ]
    if empty:
        raise ParseError(
            path,
            f"{len(empty)} из {len(doc.pictures)} картинок не получили описания от VLM "
            f"по адресу {vision.url}",
        )


def _pdf_pages(path: Path) -> int | None:
    """Число страниц PDF; `None` — не PDF или битый файл (о нём сообщит Docling)."""
    if path.suffix.lower() != ".pdf":
        return None
    try:
        pdf = pypdfium2.PdfDocument(path)
    except pypdfium2.PdfiumError:
        return None
    with pdf:
        return len(pdf)
