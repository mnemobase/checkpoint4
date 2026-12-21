"""Оценка сгенерированных ответов метриками Ragas.

Ragas импортируется внутри `_judge`: API импортирует `rag.*`, но Ragas не загружает. Судья — LLM
проекта (`llm.*`); эмбеддинги судьи (для `answer_relevancy`) — наш `embed`-сервер.
"""

import asyncio
import json
import logging
import math
import os
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import openai
import pandas as pd
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from rag.components import Components
from rag.config import Settings, get_settings
from rag.evaluation.experiment import ExperimentConfig, summarize
from rag.llm.client import RateLimiter
from rag.types import Answer, Hit, Question, is_refusal

logger = logging.getLogger(__name__)

# метрика → аргументы её `ascore`
_INPUTS = {
    "faithfulness": ("user_input", "response", "retrieved_contexts"),
    "answer_relevancy": ("user_input", "response"),
    "context_precision_with_reference": ("user_input", "reference", "retrieved_contexts"),
    "context_recall": ("user_input", "reference", "retrieved_contexts"),
    "factual_correctness": ("response", "reference"),
}
METRICS = tuple(_INPUTS)
# у неотвечаемых вопросов эталон — «в статье этого нет», поэтому только faithfulness
UNANSWERABLE_METRICS = ("faithfulness",)
_EMBED_RETRIES = 5
_BACKOFF_S = 2.0  # первая пауза после 429 или временного сбоя, дальше удваивается
_MAX_BACKOFF_S = 60.0
_TRANSIENT_ATTEMPTS = 5  # попыток при обрыве соединения, таймауте, 5xx
_TRANSIENT_STATUSES = {408, 500, 502, 503, 504}


@dataclass(frozen=True)
class RagasRow:
    """Ответ на один вопрос для судьи: `contexts` — тексты фрагментов, ушедших в промпт."""

    id: str
    question: str
    answer: str
    contexts: list[str]
    reference: str
    answerable: bool = True

    def inputs(self) -> dict[str, Any]:
        return {
            "user_input": self.question,
            "response": self.answer,
            "reference": self.reference,
            "retrieved_contexts": self.contexts,
        }


class _Progress:
    """Счётчики судьи в прогресс-баре."""

    def __init__(self, bar: Any) -> None:
        self.bar = bar
        self.counts = dict.fromkeys(("запросов", "429", "повторов", "сбоев"), 0)

    def add(self, name: str) -> None:
        self.counts[name] += 1
        self.bar.set_postfix(self.counts, refresh=False)


def applicable_metrics(row: RagasRow, metrics: Sequence[str]) -> list[str]:
    """Метрики, которые считаются для строки: без контекста или эталона судья поставил бы
    зависящим от них метрикам ноль, а не пропуск."""
    missing = set()
    if not row.contexts:
        missing.add("retrieved_contexts")
    if not row.reference.strip():
        missing.add("reference")
    return [
        m
        for m in metrics
        if (row.answerable or m in UNANSWERABLE_METRICS) and not missing & set(_INPUTS.get(m, ()))
    ]


def generate_rows(
    components: Components,
    cfg: ExperimentConfig,
    questions: list[Question],
    *,
    repeats: int,
    temperature: float,
) -> tuple[list[RagasRow], pd.DataFrame]:
    """Ответы как в `/forward`: поиск один раз на вопрос, ответ — `repeats` раз.

    Возвращает строки для судьи и таблицу с описанием вопросов и ответов в том же порядке."""
    empty = components.store.count() == 0
    jobs: list[tuple[Question, list[Hit], int]] = []
    for q in questions:
        hits = (
            []
            if empty
            else components.retriever.search(q.question, cfg.mode, cfg.k, cfg.candidates)
        )
        jobs += [(q, hits, repeat) for repeat in range(repeats)]

    def generate(job: tuple[Question, list[Hit], int]) -> Answer:
        return components.answerer.answer(job[0].question, job[1], temperature=temperature)

    with (
        ThreadPoolExecutor(max_workers=components.settings.llm.concurrency) as pool,
        logging_redirect_tqdm(),
    ):
        results = pool.map(generate, jobs)
        bar = tqdm(results, total=len(jobs), desc="Ragas: ответы", unit="отв", disable=None)
        answers: list[Answer] = list(bar)
    rows = [
        RagasRow(
            id=q.id,
            question=q.question,
            answer=answer.text,
            contexts=[s.text for s in answer.sources],
            reference=q.reference,
            answerable=q.answerable,
        )
        for (q, _, _), answer in zip(jobs, answers, strict=True)
    ]
    info = [
        {
            "id": q.id,
            "repeat": repeat,
            "source_file": q.source_file,
            "modality": q.modality,
            "category": q.category,
            "answerable": q.answerable,
            "answer": answer.text,
            "refused": answer.refused,
        }
        for (q, _, repeat), answer in zip(jobs, answers, strict=True)
    ]
    return rows, pd.DataFrame(info)


def _chain(exc: BaseException) -> Iterator[BaseException]:
    """Исключение и все его причины: Ragas и openai заворачивают исходную ошибку, а tenacity
    и instructor хранят её в попытках (`last_attempt`, `failed_attempts`)."""
    pending: list[BaseException | None] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending += [current.__cause__, current.__context__]
        last = getattr(current, "last_attempt", None)
        if last is not None and hasattr(last, "exception"):
            pending.append(last.exception())
        pending += [a.exception for a in getattr(current, "failed_attempts", None) or []]


def _has_status(exc: BaseException, codes: set[int]) -> bool:
    return any(getattr(e, "status_code", None) in codes for e in _chain(exc))


def _transient(exc: BaseException) -> bool:
    """Временный сбой: обрыв соединения, таймаут или HTTP 408/5xx."""
    return _has_status(exc, _TRANSIENT_STATUSES) or any(
        isinstance(e, openai.APIConnectionError | httpx.TransportError) for e in _chain(exc)
    )


async def _score(
    metric: Any, kwargs: dict[str, Any], deadline_s: float, progress: _Progress
) -> float:
    """`metric.ascore(**kwargs)` с повторами и экспоненциальной паузой: 429 — до `deadline_s`
    секунд, временный сбой — ещё и не больше `_TRANSIENT_ATTEMPTS` попыток."""
    end = time.monotonic() + deadline_s
    attempt = transient = 0
    while True:
        try:
            return float((await metric.ascore(**kwargs)).value)
        except Exception as exc:
            remaining = end - time.monotonic()
            throttled = _has_status(exc, {429})
            transient += not throttled
            retry = throttled or (_transient(exc) and transient < _TRANSIENT_ATTEMPTS)
            if remaining <= 0 or not retry:
                raise
            pause = min(_BACKOFF_S * 2**attempt, _MAX_BACKOFF_S, remaining)
            reason = "429" if throttled else "временный сбой"
            logger.warning("судья Ragas: %s, повтор через %.1f с", reason, pause)
            progress.add("429" if throttled else "повторов")
            await asyncio.sleep(pause)
            attempt += 1


def _judge(
    metrics: Sequence[str], settings: Settings, clients: list[Any], progress: _Progress
) -> dict[str, Any]:
    """Метрики Ragas `{имя: метрика}`; созданные клиенты добавляются в `clients` (их
    закрывает вызывающий). Частоту запросов держит `llm.requests_per_minute`."""
    from ragas.embeddings.base import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        FactualCorrectness,
        Faithfulness,
    )

    key = os.environ.get(settings.llm.api_key_env)
    if not key:
        raise ValueError(
            f"не задан ключ судьи Ragas: переменная окружения {settings.llm.api_key_env} пуста"
        )
    limiter = RateLimiter(settings.llm.requests_per_minute)

    async def pace(request: Any) -> None:
        await asyncio.to_thread(limiter.acquire)
        progress.add("запросов")

    client = openai.AsyncOpenAI(
        base_url=settings.llm.base_url,
        api_key=key,
        timeout=settings.llm.timeout_s,
        max_retries=0,  # повторами управляет _score
        http_client=openai.DefaultAsyncHttpxClient(event_hooks={"request": [pace]}),
    )
    clients.append(client)
    llm = llm_factory(settings.llm.model, client=client, temperature=0.0)
    constructors: dict[str, Any] = {
        "faithfulness": Faithfulness,
        "context_precision_with_reference": ContextPrecisionWithReference,
        "context_recall": ContextRecall,
        "factual_correctness": lambda **kw: FactualCorrectness(**kw, mode="f1"),
    }
    result = {m: constructors[m](llm=llm) for m in metrics if m != "answer_relevancy"}
    if "answer_relevancy" in metrics:
        embed_client = openai.AsyncOpenAI(
            base_url=settings.embedder.url,
            api_key="local",
            timeout=settings.llm.timeout_s,
            max_retries=_EMBED_RETRIES,
        )
        clients.append(embed_client)
        embeddings = embedding_factory("openai", model=settings.embedder.model, client=embed_client)
        result["answer_relevancy"] = AnswerRelevancy(llm=llm, embeddings=embeddings)  # type: ignore[arg-type]
    return result


def _records(
    rows: Sequence[RagasRow], scores: pd.DataFrame, metrics: Sequence[str]
) -> list[dict[str, Any]]:
    """Оценки `scores` (столбцы `id` и метрики) записями; недостающие метрики — NaN."""
    if scores["id"].astype(str).tolist() != [r.id for r in rows]:
        raise ValueError("готовые оценки не совпадают со строками ответов по id и порядку")
    table = scores.reindex(columns=list(metrics)).astype(float)
    return [
        {"id": row.id, **values} for row, values in zip(rows, table.to_dict("records"), strict=True)
    ]


def _missing_pairs(
    rows: Sequence[RagasRow], records: Sequence[dict[str, Any]], metrics: Sequence[str]
) -> list[tuple[int, str]]:
    """Пары (номер строки, метрика): метрика применима, а оценки нет (NaN)."""
    return [
        (n, name)
        for n, row in enumerate(rows)
        for name in applicable_metrics(row, metrics)
        if math.isnan(records[n][name])
    ]


def missing_scores(rows: Sequence[RagasRow], scores: pd.DataFrame, metrics: Sequence[str]) -> int:
    """Сколько применимых оценок в `scores` пусто (сбой судьи) — их досудит `evaluate`."""
    return len(_missing_pairs(rows, _records(rows, scores, metrics), metrics))


async def _fill(
    rows: list[RagasRow],
    records: list[dict[str, Any]],
    metrics: Sequence[str],
    settings: Settings,
) -> None:
    """Досуживает недостающие оценки прямо в `records`: сбой судьи — NaN, 401/403 — `ValueError`."""
    # instructor пишет ERROR на каждую неудачную попытку; повторы и сбои логирует _score
    logging.getLogger("instructor").setLevel(logging.CRITICAL)
    pairs = _missing_pairs(rows, records, metrics)
    limit = asyncio.Semaphore(settings.llm.concurrency)
    clients: list[Any] = []

    async def one(n: int, name: str) -> None:
        inputs = rows[n].inputs()
        kwargs = {key: inputs[key] for key in _INPUTS[name]}
        async with limit:
            try:
                value = await _score(judge[name], kwargs, settings.llm.retry_deadline_s, progress)
            except Exception as exc:
                if _has_status(exc, {401, 403}):
                    raise ValueError("судья Ragas: ошибка авторизации (401/403)") from exc
                # текст исключения не пишется: в нём бывают заголовки запроса
                logger.warning("%s / %s: ошибка метрики %s", rows[n].id, name, type(exc).__name__)
                progress.add("сбоев")
                return
            finally:
                bar.update()
        records[n][name] = value if math.isfinite(value) else math.nan

    with (
        tqdm(total=len(pairs), desc="Ragas: судья", unit="метр", disable=None) as bar,
        logging_redirect_tqdm(),
    ):
        progress = _Progress(bar)
        tasks: list[asyncio.Task[None]] = []
        try:
            judge = _judge(metrics, settings, clients, progress)
            tasks = [asyncio.create_task(one(n, name)) for n, name in pairs]
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for client in clients:
                await client.close()


def evaluate(
    rows: list[RagasRow],
    metrics: list[str],
    *,
    settings: Settings | None = None,
    previous: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Оценки Ragas: строка на каждую входную строку, столбцы `id` и метрики.

    Неприменимая метрика или сбой судьи — NaN. `previous` — готовые оценки тех же строк:
    судья досуживает только применимые NaN."""
    unknown = [m for m in metrics if m not in METRICS]
    if unknown:
        raise ValueError(
            f"неизвестные метрики Ragas: {', '.join(unknown)}; допустимы: {', '.join(METRICS)}"
        )
    if previous is None:
        previous = pd.DataFrame({"id": [row.id for row in rows]})
    records = _records(rows, previous, metrics)
    if _missing_pairs(rows, records, metrics):
        asyncio.run(_fill(rows, records, metrics, settings or get_settings()))
    return pd.DataFrame(records, columns=["id", *metrics])


def summarize_ragas(
    per_question: pd.DataFrame, metrics: Sequence[str], seed: int = 0
) -> pd.DataFrame:
    """Сводка `metric, group, value, std, n` по таблице «вопрос × повтор».

    Метрики усредняются по повторам внутри вопроса, затем по вопросам. `refusal_rate` — доля
    отказов у неотвечаемых вопросов, `<метрика>_repeat_std` — средний разброс между повторами."""
    frame = per_question.assign(refusal=per_question["answer"].map(is_refusal))
    by_question = frame.groupby(["id", "source_file", "modality"], sort=False)
    means = by_question[[*metrics, "refusal"]].mean().reset_index()
    parts = [summarize(means, seed=seed, metrics=metrics)]
    unanswerable = frame.loc[~frame["answerable"].astype(bool)].groupby("id")["refusal"].mean()
    refusal = pd.DataFrame({"source_file": "", "modality": "", "refusal_rate": unanswerable})
    parts.append(summarize(refusal, seed=seed, metrics=["refusal_rate"]).query("group == 'all'"))
    if frame["repeat"].nunique() > 1:
        names = {m: f"{m}_repeat_std" for m in metrics}
        spread = by_question[list(metrics)].std().reset_index().rename(columns=names)
        parts.append(
            summarize(spread, seed=seed, metrics=list(names.values())).query("group == 'all'")
        )
    return pd.concat(parts, ignore_index=True)


def coverage(rows: list[RagasRow], scores: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    """Сколько оценок по каждой метрике: `scored`, `inapplicable` и `failed` (метрика применима,
    но оценки нет)."""
    result = []
    for name in metrics:
        applicable = [name in applicable_metrics(r, metrics) for r in rows]
        scored = sum(a and p for a, p in zip(applicable, scores[name].notna(), strict=True))
        result.append((name, scored, applicable.count(False), applicable.count(True) - scored))
    return pd.DataFrame(result, columns=["metric", "scored", "inapplicable", "failed"])


def save_answers(rows: list[RagasRow], info: pd.DataFrame, path: Path) -> None:
    """Ответы с контекстами в JSONL (до судьи: сбой Ragas их не потеряет)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row, repeat in zip(rows, info["repeat"], strict=True):
            f.write(json.dumps({**asdict(row), "repeat": int(repeat)}, ensure_ascii=False) + "\n")


def load_run(run_dir: Path, metrics: Sequence[str]) -> tuple[list[RagasRow], pd.DataFrame]:
    """Готовый Ragas-прогон: строки из answers.jsonl и per_question.csv в том же порядке."""
    with (run_dir / "answers.jsonl").open(encoding="utf-8") as f:
        data = [json.loads(line) for line in f if line.strip()]
    repeats = [int(d.pop("repeat")) for d in data]
    rows = [RagasRow(**d) for d in data]
    table = pd.read_csv(run_dir / "per_question.csv", dtype={"id": str})
    for column in ("answer", "source_file", "modality", "category"):
        if column in table:
            table[column] = table[column].fillna("")  # пустая строка в CSV читается как NaN
    for name in metrics:
        if name not in table:
            table[name] = math.nan
    if table["id"].tolist() != [r.id for r in rows] or table["repeat"].tolist() != repeats:
        raise ValueError(
            f"{run_dir.name}: answers.jsonl и per_question.csv не совпадают; пересчитайте прогон"
        )
    return rows, table


def rejudge(
    rows: list[RagasRow], per_question: pd.DataFrame, metrics: list[str], seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Досуживает недостающие оценки, ответы не генерируются заново. Возвращает
    (per_question, summary, coverage)."""
    scores = evaluate(rows, metrics, previous=per_question.reindex(columns=["id", *metrics]))
    per_question = per_question.assign(**{m: scores[m].to_numpy() for m in metrics})
    summary = summarize_ragas(per_question, metrics, seed=seed)
    return per_question, summary, coverage(rows, scores, metrics)


def run_ragas(
    components: Components,
    cfg: ExperimentConfig,
    questions: list[Question],
    *,
    repeats: int,
    temperature: float,
    metrics: list[str],
    answers_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Ответы → `answers_path` → судья → (per_question, summary, coverage)."""
    rows, info = generate_rows(components, cfg, questions, repeats=repeats, temperature=temperature)
    save_answers(rows, info, answers_path)
    return rejudge(rows, info, metrics, seed=cfg.seed)
