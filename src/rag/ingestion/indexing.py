"""Индексация файла: разбор → чанки → эмбеддинги → Qdrant."""

import time
from dataclasses import dataclass
from pathlib import Path

from rag.components import Components
from rag.ingestion.chunking import chunk_document
from rag.ingestion.parsing import file_sha256, parse_file


@dataclass(frozen=True)
class IndexResult:
    n_chunks: int
    n_pages: int
    seconds: float


def index_file(
    path: Path,
    components: Components,
    *,
    chunk_size: int | None = None,
    with_pictures: bool = True,
    source_file: str | None = None,
) -> IndexResult:
    """Индексирует файл; `doc_id` — sha256 содержимого, старые точки документа заменяются."""
    started = time.monotonic()
    settings, store = components.settings, components.store
    doc_id = file_sha256(path)
    doc = parse_file(path, settings)
    chunks = chunk_document(
        doc,
        doc_id=doc_id,
        source_file=path.name if source_file is None else source_file,
        chunk_size=settings.chunking.chunk_size if chunk_size is None else chunk_size,
        with_pictures=with_pictures,
    )
    store.ensure(components.embedder.dim)
    store.delete_doc(doc_id)
    if chunks:
        texts = [c.context_text for c in chunks]
        store.upsert(
            chunks,
            components.embedder.embed_documents(texts),
            components.bm25.encode_documents(texts),
        )
    return IndexResult(len(chunks), len(doc.pages), time.monotonic() - started)
