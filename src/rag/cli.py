"""CLI ядра: `python -m rag.cli index | experiment | translate | ragas | ragas-rejudge`."""

import json
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import typer

from rag.components import build_components
from rag.config import get_settings
from rag.errors import DependencyUnavailable
from rag.evaluation import ragas as ragas_eval
from rag.evaluation.experiment import ExperimentConfig, evaluate, save_run
from rag.ingestion.indexing import index_file
from rag.ingestion.parsing import ParseError
from rag.llm.client import LLM
from rag.search.augment import CACHE_FILE, components_augmenter, rewrite
from rag.search.retriever import Mode
from rag.types import load_questions

app = typer.Typer(help="Командная строка RAG-сервиса", no_args_is_help=True)

ModeOption = Annotated[Mode, typer.Option(help="Режим поиска")]
Dataset = Annotated[str, typer.Option(help="Файл вопросов JSONL")]
Overwrite = Annotated[
    bool, typer.Option("--overwrite", help="Перезаписать существующий runs/<name>")
]


@contextmanager
def _exit_on_error(*extra: type[Exception]) -> Iterator[None]:
    """Ожидаемые ошибки — строкой в stderr и кодом 1, без трассировки."""
    expected: tuple[type[Exception], ...] = (ValueError, OSError, DependencyUnavailable, *extra)
    try:
        yield
    except expected as e:
        typer.echo(f"ошибка: {e}", err=True)
        raise typer.Exit(1) from None


def _new_run(overwrite: bool, **params: Any) -> ExperimentConfig:
    """Проверенные параметры прогона; существующий каталог без `overwrite` — выход с кодом 1."""
    try:
        cfg = ExperimentConfig(**params)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from None
    runs = get_settings().paths.runs
    if (runs / cfg.name).exists() and not overwrite:
        typer.echo(f"прогон {cfg.name} уже есть в {runs}; укажите --overwrite", err=True)
        raise typer.Exit(1)
    return cfg


@app.command()
def index(
    paths: Annotated[list[Path], typer.Argument(help="Файлы или каталоги с документами")],
    collection: Annotated[str | None, typer.Option(help="Коллекция Qdrant")] = None,
    chunk_size: Annotated[int | None, typer.Option(help="Размер чанка в токенах")] = None,
    no_pictures: Annotated[
        bool, typer.Option("--no-pictures", help="Без описаний картинок")
    ] = False,
) -> None:
    """Индексирует файлы; из каталога берутся файлы с допустимым расширением."""
    settings = get_settings()
    suffixes = settings.parsing.suffixes
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files += sorted(
                p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in suffixes
            )
        elif not path.is_file():
            raise typer.BadParameter(f"путь не найден: {path}")
        elif path.suffix.lower() in suffixes:
            files.append(path)
        else:
            typer.echo(f"{path.name}: пропущен — расширение не поддерживается", err=True)
    if not files:
        typer.echo("файлы для индексации не найдены")
        return
    components = build_components(settings, collection=collection)
    failed = 0
    for file in files:
        try:
            result = index_file(
                file, components, chunk_size=chunk_size, with_pictures=not no_pictures
            )
        except (ParseError, DependencyUnavailable) as e:
            failed += 1
            typer.echo(f"{file.name}: ошибка — {e}", err=True)
            continue
        typer.echo(
            f"{file.name}: чанков {result.n_chunks}, страниц {result.n_pages}, "
            f"{result.seconds:.1f} с"
        )
    typer.echo(f"Готово: проиндексировано {len(files) - failed} из {len(files)}")
    if failed:
        raise typer.Exit(1)


@app.command()
def experiment(
    name: Annotated[str, typer.Option(help="Имя прогона (каталог runs/<name>)")],
    collection: Annotated[str, typer.Option(help="Коллекция Qdrant")],
    mode: ModeOption,
    k: Annotated[int, typer.Option(help="Сколько чанков идёт в контекст")] = 10,
    candidates: Annotated[int, typer.Option(help="Кандидатов для реранкера")] = 15,
    augment: Annotated[str, typer.Option(help="Аугментации через запятую: en,typos")] = "",
    corpus_fraction: Annotated[float, typer.Option(help="Доля чанков статей-помех")] = 1.0,
    seed: Annotated[int, typer.Option(help="Seed выборки корпуса и бутстрэпа")] = 0,
    dataset: Dataset = "eval/questions.jsonl",
    overwrite: Overwrite = False,
) -> None:
    """Retrieval-эксперимент по датасету: метрики сохраняются в runs/<name>."""
    cfg = _new_run(
        overwrite,
        name=name,
        collection=collection,
        mode=mode,
        k=k,
        candidates=candidates,
        augment=[a.strip() for a in augment.split(",") if a.strip()],
        dataset=dataset,
        corpus_fraction=corpus_fraction,
        seed=seed,
    )
    settings = get_settings()
    components = build_components(settings, collection=cfg.collection)
    augmenter = components_augmenter(components, cfg.seed) if cfg.augment else None
    with _exit_on_error():
        per_question, summary = evaluate(cfg, components.retriever, augmenter)
    path = save_run(cfg, per_question, summary, settings.paths.runs, overwrite=overwrite)
    for row in summary[summary["group"] == "all"].itertuples(index=False):
        typer.echo(f"{row.metric}: {row.value:.4f} ± {row.std:.4f}")
    typer.echo(f"Сохранено: {path} (вопросов: {len(per_question)})")


@app.command()
def translate(
    input: Annotated[Path, typer.Option(help="Вопросы JSONL")] = Path("eval/questions.jsonl"),
    output: Annotated[Path, typer.Option(help="Куда записать перевод")] = Path(
        "eval/questions_en.jsonl"
    ),
) -> None:
    """Переводит вопросы на английский (аугментация `en`, тот же кэш LLM): те же `id`,
    `language="en"`, остальные поля, включая `reference`, без изменений."""
    settings = get_settings()
    cache = settings.paths.runs / CACHE_FILE
    with _exit_on_error(KeyError):
        llm = LLM(settings.llm)
        rows = [
            json.loads(line)
            for line in input.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for row in rows:
            row |= {"question": rewrite("en", row["question"], llm, cache), "language": "en"}
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    typer.echo(f"Переведено вопросов: {len(rows)} → {output}")


@app.command()
def ragas(
    name: Annotated[str, typer.Option(help="Имя прогона, например ragas_hybrid")],
    mode: ModeOption,
    repeats: Annotated[int, typer.Option(min=1, help="Сколько раз генерировать ответ")] = 1,
    temperature: Annotated[float, typer.Option(help="Температура генерации ответа")] = 0.1,
    collection: Annotated[str | None, typer.Option(help="Коллекция Qdrant")] = None,
    k: Annotated[int | None, typer.Option(help="Чанков в контексте (как /forward)")] = None,
    seed: Annotated[int, typer.Option(help="Seed бутстрэпа")] = 0,
    dataset: Dataset = "eval/questions.jsonl",
    overwrite: Overwrite = False,
) -> None:
    """Ragas-оценка ответов режима: поиск и ответ как в /forward, затем судья Ragas.

    Итог — runs/<name>/{params.json, per_question.csv, summary.csv}."""
    settings = get_settings()
    cfg = _new_run(
        overwrite,
        name=name,
        collection=collection or settings.qdrant.collection,
        mode=mode,
        k=k or settings.retrieval.k,
        candidates=settings.rerank.candidates,
        dataset=dataset,
        seed=seed,
        kind="ragas",
    )
    run_dir = settings.paths.runs / cfg.name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    components = build_components(settings, collection=cfg.collection)
    params: dict[str, Any] = {
        "repeats": repeats,
        "temperature": temperature,
        "metrics": list(ragas_eval.METRICS),
    }
    with _exit_on_error():
        questions = load_questions(Path(cfg.dataset))
        result = ragas_eval.run_ragas(
            components, cfg, questions, **params, answers_path=run_dir / "answers.jsonl"
        )
    _save_ragas(cfg, params, *result)


@app.command("ragas-rejudge")
def ragas_rejudge(
    name: Annotated[str, typer.Option(help="Имя готового Ragas-прогона, например ragas_bm25")],
) -> None:
    """Досуживает готовый Ragas-прогон: судья только для оценок, где был сбой (NaN).

    Ответы берутся из runs/<name>/answers.jsonl и заново не генерируются; per_question.csv и
    summary.csv перезаписываются, только если появилась хотя бы одна новая оценка."""
    run_dir = get_settings().paths.runs / name
    with _exit_on_error():
        params = json.loads((run_dir / "params.json").read_text(encoding="utf-8"))
        cfg = ExperimentConfig.model_validate(
            {k: v for k, v in params.items() if k in ExperimentConfig.model_fields}
        )
        if cfg.kind != "ragas":
            raise ValueError(f"{name} — не Ragas-прогон")
        metrics = list(params.get("metrics") or ragas_eval.METRICS)
        rows, per_question = ragas_eval.load_run(run_dir, metrics)
        before = ragas_eval.missing_scores(rows, per_question, metrics)
        if not before:
            typer.echo(f"пропуск: {name} (все применимые оценки есть)")
            return
        typer.echo(f"-> {name}: досуживание {before} оценок без результата")
        per_question, summary, coverage = ragas_eval.rejudge(
            rows, per_question, metrics, seed=cfg.seed
        )
    after = int(coverage["failed"].sum())
    if after == before:
        typer.echo(f"{name}: новых оценок нет (сбой {after}); повторите позже", err=True)
        return
    extra = {k: params[k] for k in ("repeats", "temperature", "metrics") if k in params}
    typer.echo(f"{name}: досужено {before - after} из {before}")
    _save_ragas(cfg, extra, per_question, summary, coverage)


def _save_ragas(
    cfg: ExperimentConfig,
    extra: dict[str, Any],
    per_question: pd.DataFrame,
    summary: pd.DataFrame,
    coverage: pd.DataFrame,
) -> None:
    """Сохраняет Ragas-прогон и печатает метрики и полноту оценок."""
    runs = get_settings().paths.runs
    path = save_run(cfg, per_question, summary, runs, overwrite=True, extra=extra)
    for row in summary[summary["group"] == "all"].itertuples(index=False):
        typer.echo(f"{row.metric}: {row.value:.4f} ± {row.std:.4f} (n={row.n})")
    typer.echo(f"Сохранено: {path} (ответов: {len(per_question)})")
    for c in coverage.itertuples(index=False):
        line = f"{c.metric}: оценено {c.scored}, неприменимо {c.inapplicable}, сбой {c.failed}"
        typer.echo(
            ("ВНИМАНИЕ: нет оценки судьи — " + line) if c.failed else line, err=bool(c.failed)
        )


if __name__ == "__main__":
    app()
