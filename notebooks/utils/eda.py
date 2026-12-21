"""Вспомогательные функции EDA.ipynb: признаки качества чанков, разбор картинок и их
VLM-описаний, тексты страниц PDF, лексическое пересечение и время разбора."""

import os
import re
import tempfile
import time
from pathlib import Path

import httpx
import pandas as pd
import pypdfium2
from docling_core.types.doc import DoclingDocument

from rag.config import Settings
from rag.ingestion.parsing import parse_file
from rag.types import Chunk

_WORD = re.compile(r"[a-zа-яё0-9]+")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_STOP_WORDS = (
    "the and for are was were with that this from what which how why does into than then "
    "they their its not but can has have been use used using when where who whom these those "
    "что как для это при чем чём какой какая какие каких каким почему ли или так также его "
    "она они был была было были есть если над под между по из на не от до"
)
_STOP = frozenset(_STOP_WORDS.split())
# слова, по которым VLM-описание отличается от простого переписывания текста картинки
_DESCRIPTIVE = re.compile(
    r"\b(shows?|showing|depicts?|illustrat\w*|diagram|chart|graph|plot|figure|image|"
    r"axis|axes|arrows?|blocks?|layers?|matrix|heatmap|curve|bars?)\b",
    re.IGNORECASE,
)
_REFERENCES = re.compile(r"^\s*(\d+\s*)?(references|bibliography)\b", re.IGNORECASE)
_CITATION = re.compile(r"\b(arXiv|Proceedings|Conference|Journal|In NIPS|In ICML|In ACL)\b")


def words(text: str) -> set[str]:
    """Значимые слова текста: нижний регистр, длина от 3 символов, без стоп-слов."""
    return {w for w in _WORD.findall(text.lower()) if len(w) >= 3 and w not in _STOP}


def overlap(query: str, text: str) -> float:
    """Доля значимых слов `query`, встречающихся в `text` (NaN, если слов нет)."""
    q = words(query)
    return len(q & words(text)) / len(q) if q else float("nan")


def normalize(text: str) -> str:
    """Текст для поиска дубликатов: только буквы и цифры в нижнем регистре."""
    return " ".join(_WORD.findall(text.lower()))


def chunk_flags(chunks: list[Chunk]) -> pd.DataFrame:
    """Строка на чанк с признаками проблем разбора (см. раздел 2 ноутбука)."""
    rows = []
    for c in chunks:
        chars = [ch for ch in c.text if not ch.isspace()]
        letters = [ch for ch in chars if ch.isalpha()]
        tokens = c.text.split()
        single = sum(len(t) == 1 for t in tokens) / len(tokens) if tokens else 0.0
        heading = any(_REFERENCES.match(h) for h in c.headings)
        rows.append(
            {
                "source_file": c.source_file,
                "idx": c.idx,
                "modality": c.modality,
                "n_tokens": c.n_tokens,
                "norm": normalize(c.text),
                "garbage_ratio": 1 - len(letters) / len(chars) if chars else 1.0,
                "broken_formula": "formula-not-decoded" in c.text
                or (len(tokens) >= 10 and single >= 0.35),
                "references": heading or len(_CITATION.findall(c.text)) >= 2,
                "non_english": len(letters) >= 20
                and sum(ch.isascii() for ch in letters) / len(letters) < 0.8,
                "text": c.text,
            }
        )
    df = pd.DataFrame(rows)
    df["empty"] = df["norm"] == ""
    df["duplicate"] = df["norm"].duplicated(keep="first") & ~df["empty"]
    df["garbage"] = df["garbage_ratio"] > 0.5
    return df


def page_texts(pdf: Path) -> dict[int, str]:
    """Текстовый слой PDF по страницам (номера с 1), без разбора Docling."""
    document = pypdfium2.PdfDocument(pdf)
    try:
        return {i + 1: page.get_textpage().get_text_range() for i, page in enumerate(document)}
    finally:
        document.close()


def picture_kind(description: str | None, page_text: str) -> str:
    """Грубая разметка VLM-описания для отбора примеров (решение — за чтением глазами)."""
    if description is None:
        return "нет описания"
    if not description.strip():
        return "пустое"
    numbers = set(_NUMBER.findall(description)) - set(_NUMBER.findall(page_text))
    content = words(_DESCRIPTIVE.sub(" ", description))
    support = len(content & words(page_text)) / len(content) if content else 1.0
    if len(numbers) >= 2 or support < 0.2:
        return "возможная галлюцинация"
    if not _DESCRIPTIVE.search(description) and support >= 0.6:
        return "только OCR"
    return "описание"


def picture_table(doc: DoclingDocument, source_file: str, pages: dict[int, str]) -> pd.DataFrame:
    """Строка на картинку: страница, метка, доля площади страницы, подпись и VLM-описание."""
    rows = []
    for pic in doc.pictures:
        prov = pic.prov[0] if pic.prov else None
        page_no = prov.page_no if prov else None
        size = doc.pages[page_no].size if page_no in doc.pages else None
        area = prov.bbox.area() / (size.width * size.height) if prov and size else None
        meta = pic.meta.description if pic.meta else None
        description = meta.text if meta else None
        text = pages.get(page_no, "") if page_no else ""
        rows.append(
            {
                "source_file": source_file,
                "page": page_no,
                "label": pic.label.value,
                "area_share": area,
                "caption": pic.caption_text(doc),
                "description": description,
                "desc_words": len(description.split()) if description else 0,
                "kind": picture_kind(description, text),
            }
        )
    return pd.DataFrame(rows)


def time_parse(paths: list[Path], settings: Settings, *, vision: bool) -> pd.DataFrame:
    """Время свежего разбора файлов (с VLM или без) во временный кэш: рабочий кэш
    `paths.parsed` не читается и не пополняется. Первый файл включает загрузку моделей."""
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        fresh = settings.model_copy(
            update={
                "paths": settings.paths.model_copy(update={"parsed": Path(tmp)}),
                "vision": settings.vision.model_copy(update={"enabled": vision}),
            }
        )
        for path in paths:
            started = time.monotonic()
            parse_file(path, fresh)
            rows.append(
                {"source_file": path.name, "vlm": vision, "seconds": time.monotonic() - started}
            )
    return pd.DataFrame(rows)


def api_documents(base_url: str) -> pd.DataFrame | None:
    """Документы сервиса из `GET /documents` (время индексации `parse_seconds`) под учётной
    записью ADMIN_USERNAME/ADMIN_PASSWORD; `None`, если API недоступен или нет учётных данных."""
    user, password = os.environ.get("ADMIN_USERNAME"), os.environ.get("ADMIN_PASSWORD")
    if not user or not password:
        print("ADMIN_USERNAME/ADMIN_PASSWORD не заданы — время из API пропущено")
        return None
    try:
        with httpx.Client(base_url=base_url, timeout=10) as client:
            login = client.post("/auth/token", data={"username": user, "password": password})
            login.raise_for_status()
            headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
            page = client.get("/documents", params={"limit": 100}, headers=headers)
            page.raise_for_status()
    except httpx.HTTPError as exc:
        print(f"API {base_url} недоступен ({exc}) — время из API пропущено")
        return None
    return pd.DataFrame(page.json()["items"])
