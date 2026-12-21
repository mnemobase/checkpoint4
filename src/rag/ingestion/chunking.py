"""Чанкинг DoclingDocument по структуре документа на токенизаторе модели эмбеддера."""

from functools import lru_cache
from typing import Any, Literal

from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.types.doc import DocItem, DocItemLabel, DoclingDocument

from rag.types import Chunk

# HF-репозиторий токенизатора той же модели, что эмбеддит чанки (GGUF Qwen3-Embedding-0.6B)
TOKENIZER_REPO = "Qwen/Qwen3-Embedding-0.6B"
_PICTURE_LABELS = {DocItemLabel.PICTURE, DocItemLabel.CHART}


@lru_cache(maxsize=1)
def _hf_tokenizer() -> Any:
    from transformers import AutoTokenizer  # импорт тяжёлый

    return AutoTokenizer.from_pretrained(TOKENIZER_REPO)


def chunk_document(
    doc: DoclingDocument,
    *,
    doc_id: str,
    source_file: str,
    chunk_size: int,
    with_pictures: bool = True,
) -> list[Chunk]:
    """Режет документ на чанки не длиннее `chunk_size` токенов.

    `context_text` — текст с заголовками: его эмбеддят, по нему считается `n_tokens`.
    `with_pictures=False` — без VLM-описаний картинок (подписи остаются)."""
    if not with_pictures:
        doc = _without_picture_descriptions(doc)
    tokenizer = HuggingFaceTokenizer(tokenizer=_hf_tokenizer(), max_tokens=chunk_size)
    chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True)
    chunks: list[Chunk] = []
    for raw in chunker.chunk(doc):
        text = raw.text.strip()
        if not text:
            continue
        items: list[DocItem] = raw.meta.doc_items  # type: ignore[attr-defined]
        pages = [p.page_no for item in items for p in item.prov]
        context = chunker.contextualize(raw)
        idx = len(chunks)
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}:{idx:05d}",
                doc_id=doc_id,
                source_file=source_file,
                idx=idx,
                text=text,
                context_text=context,
                headings=list(raw.meta.headings or []),  # type: ignore[attr-defined]
                page_start=min(pages) if pages else None,
                page_end=max(pages) if pages else None,
                n_tokens=tokenizer.count_tokens(context),
                modality=_modality(items),
            )
        )
    return chunks


def _modality(items: list[DocItem]) -> Literal["text", "table", "picture"]:
    labels = {item.label for item in items}
    if labels & _PICTURE_LABELS:
        return "picture"
    if DocItemLabel.TABLE in labels:
        return "table"
    return "text"


def _without_picture_descriptions(doc: DoclingDocument) -> DoclingDocument:
    copy = doc.model_copy(deep=True)
    for picture in copy.pictures:
        if picture.meta is not None:
            picture.meta.description = None
    return copy
