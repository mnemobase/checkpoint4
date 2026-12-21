"""Retrieval-эксперимент: прогон eval-набора, сводка с бутстрэпом и сохранение в `runs/<name>/`."""

import json
import math
import random
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from rag.evaluation.metrics import bootstrap_means, hit_at_k, mrr_at_k, recall_at_k
from rag.llm.answer import context_tokens
from rag.search.augment import AUGMENTATIONS
from rag.search.retriever import Mode, Retriever
from rag.search.store import VectorStore
from rag.types import Hit, Question, load_questions

METRICS = ("mrr@10", "hit@5", "recall@5", "context_tokens", "latency_ms")
COLUMNS = ["id", "source_file", "modality", "category", *METRICS, "top_files"]
SUMMARY_COLUMNS = ["metric", "group", "value", "std", "n"]
K_RRF = 60
_DEPTH = 10  # глубина поиска для mrr@10

Augmenter = Callable[[str, str], list[str]]


class ExperimentConfig(BaseModel):
    """Параметры прогона; `name` — имя каталога `runs/<name>`, поэтому без `/` и `..`.

    `kind`: `retrieval` — метрики поиска (`run_retrieval_eval`), `ragas` — оценка
    сгенерированных ответов (`rag.evaluation.ragas`, только из CLI)."""

    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$", max_length=200)]
    collection: Annotated[str, Field(min_length=1)]
    mode: Mode
    k: Annotated[int, Field(ge=1)] = 10
    candidates: Annotated[int, Field(ge=1)] = 15
    augment: list[str] = []
    dataset: str = "eval/questions.jsonl"
    corpus_fraction: Annotated[float, Field(ge=0.0, le=1.0)] = 1.0
    seed: int = 0
    kind: Literal["retrieval", "ragas"] = "retrieval"

    @field_validator("augment")
    @classmethod
    def _known_augmentations(cls, value: list[str]) -> list[str]:
        unknown = [a for a in value if a not in AUGMENTATIONS]
        if unknown:
            raise ValueError(
                f"неизвестные аугментации: {', '.join(unknown)}; "
                f"допустимы: {', '.join(AUGMENTATIONS)}"
            )
        return value


class RunParams(ExperimentConfig):
    """Параметры сохранённого прогона: `ExperimentConfig` и параметры Ragas-прогона
    (`repeats`, `temperature`, `metrics`; у retrieval-прогонов их нет)."""

    repeats: int | None = None
    temperature: float | None = None
    metrics: list[str] | None = None


def rrf_fuse(lists: Sequence[Sequence[Hit]], limit: int) -> list[Hit]:
    """Слияние списков по рангам (RRF) по `chunk_id`; при равенстве выше встретившийся раньше."""
    scores: dict[str, float] = {}
    hits: dict[str, Hit] = {}
    for result in lists:
        for rank, hit in enumerate(result, start=1):
            cid = hit.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (K_RRF + rank)
            hits.setdefault(cid, hit)
    order = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [Hit(chunk=hits[cid].chunk, score=scores[cid]) for cid in order[:limit]]


def corpus_chunk_ids(
    store: VectorStore, targets: set[str], fraction: float, seed: int
) -> list[str] | None:
    """Чанки, по которым идёт поиск: все чанки целевых статей и случайная доля `fraction`
    чанков остальных. `None` — без фильтра."""
    if fraction >= 1.0:
        return None
    chunks = store.chunks()
    target_ids = sorted(c.chunk_id for c in chunks if c.source_file in targets)
    others = sorted(c.chunk_id for c in chunks if c.source_file not in targets)
    sample = random.Random(seed).sample(others, math.floor(len(others) * fraction))
    return target_ids + sorted(sample)


def run_retrieval_eval(
    cfg: ExperimentConfig,
    retriever: Retriever,
    questions: list[Question],
    augmenter: Augmenter | None = None,
) -> pd.DataFrame:
    """Строка на каждый отвечаемый вопрос: метрики поиска, объём контекста и задержка.

    С `cfg.augment` запросы-аугментации ищутся вместе с исходным и сливаются RRF. `latency_ms`
    включает аугментацию, поэтому сравнима только при одинаково заполненном кэше LLM."""
    if cfg.augment and augmenter is None:
        raise ValueError(f"для аугментаций {cfg.augment} не передан augmenter")
    targets = {q.source_file for q in questions if q.source_file}
    store = retriever.store
    indexed = {c.source_file for c in store.chunks()} if store.exists() else set()
    if targets and not targets & indexed:
        raise ValueError(
            f"в коллекции {cfg.collection!r} нет чанков файлов из датасета: "
            f"{', '.join(sorted(targets))}"
        )
    chunk_ids = corpus_chunk_ids(store, targets, cfg.corpus_fraction, cfg.seed)
    depth = max(cfg.k, _DEPTH)

    def search(query: str) -> list[Hit]:
        return retriever.search(query, cfg.mode, depth, cfg.candidates, chunk_ids)

    rows = []
    for q in (q for q in questions if q.answerable):
        started = time.perf_counter()
        hits = search(q.question)
        if cfg.augment and augmenter is not None:
            extra = [search(t) for kind in cfg.augment for t in augmenter(q.question, kind)]
            hits = rrf_fuse([hits, *extra], depth)
        latency_ms = (time.perf_counter() - started) * 1000
        rows.append(
            {
                "id": q.id,
                "source_file": q.source_file,
                "modality": q.modality,
                "category": q.category,
                "mrr@10": mrr_at_k(hits, q, 10),
                "hit@5": hit_at_k(hits, q, 5),
                "recall@5": recall_at_k(hits, q, 5),
                "context_tokens": context_tokens(hits[: cfg.k]),
                "latency_ms": latency_ms,
                "top_files": [h.chunk.source_file for h in hits[:5]],
            }
        )
    return pd.DataFrame(rows, columns=COLUMNS)


def summarize(
    per_question: pd.DataFrame, seed: int = 0, metrics: Sequence[str] = METRICS
) -> pd.DataFrame:
    """Сводка `metric, group, value, std, n`: среднее и бутстрэп-std среднего по группам
    `all`, `paper:<file>`, `modality:<m>`; `n` — число значений без пропусков (NaN)."""
    groups: list[tuple[str, pd.DataFrame]] = [("all", per_question)]
    groups += [(f"paper:{f}", g) for f, g in per_question.groupby("source_file", sort=True)]
    groups += [(f"modality:{m}", g) for m, g in per_question.groupby("modality", sort=True)]
    rows = []
    for name, frame in groups:
        for metric in metrics:
            present = frame[metric].dropna().astype(float).tolist()
            value = std = math.nan
            if present:
                value = sum(present) / len(present)
                std = float(bootstrap_means(present, seed=seed).std())
            rows.append((metric, name, value, std, len(present)))
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def evaluate(
    cfg: ExperimentConfig, retriever: Retriever, augmenter: Augmenter | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Прогон по датасету `cfg.dataset`: (per_question, summary)."""
    per_question = run_retrieval_eval(cfg, retriever, load_questions(Path(cfg.dataset)), augmenter)
    return per_question, summarize(per_question, seed=cfg.seed)


def save_run(
    cfg: ExperimentConfig,
    per_question: pd.DataFrame,
    summary: pd.DataFrame,
    runs_dir: Path,
    *,
    overwrite: bool = False,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Пишет `runs_dir/<name>/{params.json, per_question.csv, summary.csv}`.

    `extra` — параметры прогона сверх `cfg`. С `overwrite` прочие файлы каталога (например,
    answers.jsonl) остаются."""
    path = runs_dir / cfg.name
    if path.exists() and not overwrite:
        raise FileExistsError(f"прогон {cfg.name} уже есть: {path}")
    path.mkdir(parents=True, exist_ok=True)
    params = {
        **cfg.model_dump(mode="json"),
        **(extra or {}),
        "created_at": datetime.now(UTC).isoformat(),
        "n_questions": len(per_question),
    }
    (path / "params.json").write_text(
        json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    table = per_question.copy()
    if "top_files" in table:
        table["top_files"] = [json.dumps(t, ensure_ascii=False) for t in table["top_files"]]
    table.to_csv(path / "per_question.csv", index=False)
    summary.to_csv(path / "summary.csv", index=False)
    return path
