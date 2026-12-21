"""Метрики качества поиска и бутстрэп."""

import numpy as np
from numpy.typing import ArrayLike

from rag.types import Chunk, Hit, Question


def _pages(chunk: Chunk) -> range:
    """Страницы чанка; пустой диапазон, если страницы неизвестны."""
    if chunk.page_start is None or chunk.page_end is None:
        return range(0)
    return range(chunk.page_start, chunk.page_end + 1)


def is_relevant(chunk: Chunk, q: Question) -> bool:
    """Чанк релевантен: тот же файл и страницы пересекаются с source_pages."""
    if chunk.source_file != q.source_file:
        return False
    return any(p in q.source_pages for p in _pages(chunk))


def mrr_at_k(hits: list[Hit], q: Question, k: int = 10) -> float:
    """Обратный ранг первого релевантного чанка среди top-k (0.0, если нет)."""
    for rank, hit in enumerate(hits[:k], start=1):
        if is_relevant(hit.chunk, q):
            return 1.0 / rank
    return 0.0


def hit_at_k(hits: list[Hit], q: Question, k: int = 5) -> float:
    """1.0, если среди top-k есть релевантный чанк, иначе 0.0."""
    return float(any(is_relevant(h.chunk, q) for h in hits[:k]))


def recall_at_k(hits: list[Hit], q: Question, k: int = 5) -> float:
    """Доля source_pages, покрытых чанками top-k нужного файла."""
    wanted = set(q.source_pages)
    if not wanted:
        return 0.0
    covered: set[int] = set()
    for hit in hits[:k]:
        if hit.chunk.source_file == q.source_file:
            covered.update(wanted.intersection(_pages(hit.chunk)))
    return len(covered) / len(wanted)


def bootstrap_means(values: ArrayLike, n: int = 1000, seed: int = 0) -> np.ndarray:
    """Средние `n` бутстрэп-выборок из `values` (без пропусков NaN)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    return np.random.default_rng(seed).choice(arr, size=(n, arr.size), replace=True).mean(axis=1)
