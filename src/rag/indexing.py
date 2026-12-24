"""Индексация файла: разбор → чанки → эмбеддинги → Qdrant."""

import time
from dataclasses import dataclass
from pathlib import Path

from rag.retrieval import RAG


@dataclass(frozen=True)
class IndexResult:
    n_chunks: int
    n_pages: int
    seconds: float


def index_file(
    path: Path,
    components: RAG,
    *,
    source_file: str | None = None,
) -> IndexResult:
    """Индексирует файл; `doc_id` — sha256 содержимого, старые точки документа заменяются."""
    from rag.chunking import chunk_document
    from rag.parsing import file_sha256, parse_file

    started = time.monotonic()
    settings, store = components.settings, components.store
    doc_id = file_sha256(path)
    doc = parse_file(path, settings)
    chunks = chunk_document(
        doc,
        doc_id=doc_id,
        source_file=path.name if source_file is None else source_file,
        chunk_size=settings.chunking.chunk_size,
    )
    store.ensure(components.embedder.dim)
    if chunks:
        texts = [c.context_text for c in chunks]
        dense = components.embedder.embed_documents(texts)
        sparse = components.bm25.encode_documents(texts)
        store.delete_doc(doc_id)
        store.upsert(chunks, dense, sparse)
    return IndexResult(len(chunks), len(doc.pages), time.monotonic() - started)
