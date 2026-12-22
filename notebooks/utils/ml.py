"""Вспомогательные функции ML.ipynb: загрузка прогонов из `runs/`, сводные таблицы, бутстрэп
и разбор ошибок поиска. Прогоны делает `scripts/run_experiments.sh`; ноутбук их только читает."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from rag.evaluation.metrics import bootstrap_means

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")
AUGMENTS = ("en", "paraphrase", "typos", "hyde", "all")
MODE_COLORS = {
    "bm25": "#257de0",
    "dense": "#f47230",
    "hybrid": "#00b894",
    "hybrid_rerank": "#f2a600",
}


@dataclass(frozen=True)
class Run:
    """Сохранённый прогон `runs/<name>`: параметры, строки по вопросам и сводка."""

    name: str
    params: dict[str, Any]
    per_question: pd.DataFrame
    summary: pd.DataFrame

    def metric(self, metric: str, group: str = "all") -> tuple[float, float, int]:
        """Среднее, бутстрэп-std и `n` метрики в группе сводки (NaN, если строки нет)."""
        rows = self.summary[(self.summary["metric"] == metric) & (self.summary["group"] == group)]
        if rows.empty:
            return math.nan, math.nan, 0
        row = rows.iloc[0]
        return float(row["value"]), float(row["std"]), int(row["n"])


def expected_runs() -> dict[str, str]:
    """Все прогоны, которые делает `scripts/run_experiments.sh`: `{имя: раздел скрипта}`."""
    names = {f"mode_{m}": "retrieval" for m in MODES}
    names |= {f"chunk_{s}": "retrieval" for s in (256, 1024)}
    names |= {f"cand_{n}": "retrieval" for n in (10, 30)}
    names |= {f"k_{k}": "retrieval" for k in (3, 5, 8, 12)}
    names |= {f"novlm_{m}": "retrieval" for m in MODES}
    names |= {
        f"corpus_{p}_{m}": "retrieval"
        for m in ("bm25", "dense", "hybrid_rerank")
        for p in (0, 25, 50)
    }
    names |= {f"aug_{a}_{m}": "augment" for m in ("hybrid", "hybrid_rerank") for a in AUGMENTS}
    names["aug_en_bm25"] = "augment"
    names |= {f"ragas_{m}": "ragas" for m in MODES}
    names |= {"ragas_best_rep3": "ragas", "ragas_hybrid_rep3": "ragas"}
    return names


def load_run(runs_dir: Path, name: str, section: str) -> Run | None:
    """Прогон `runs_dir/<name>`; если его нет — печатает подсказку и возвращает `None`."""
    path = runs_dir / name
    if not (path / "summary.csv").exists():
        print(f"нет прогона {name} — запустите scripts/run_experiments.sh {section}")
        return None
    params_file = path / "params.json"
    params = json.loads(params_file.read_text(encoding="utf-8")) if params_file.exists() else {}
    per_question = pd.read_csv(path / "per_question.csv")
    if "top_files" in per_question:
        per_question["top_files"] = per_question["top_files"].map(json.loads)
    return Run(name, params, per_question, pd.read_csv(path / "summary.csv"))


def load_runs(runs_dir: Path, names: dict[Any, str], section: str) -> dict[Any, Run]:
    """`{метка: прогон}` только для найденных прогонов из `{метка: имя}`."""
    loaded = {label: load_run(runs_dir, name, section) for label, name in names.items()}
    return {label: run for label, run in loaded.items() if run is not None}


def inventory(runs_dir: Path) -> pd.DataFrame:
    """Какие из ожидаемых прогонов есть и с какими параметрами."""
    rows = []
    for name, section in expected_runs().items():
        params_file = runs_dir / name / "params.json"
        done = (runs_dir / name / "summary.csv").exists() and params_file.exists()
        params = json.loads(params_file.read_text(encoding="utf-8")) if done else {}
        keys = ("collection", "mode", "k", "candidates", "augment", "corpus_fraction", "repeats")
        rows.append(
            {"прогон": name, "раздел": section, "есть": done, **{k: params.get(k) for k in keys}}
        )
    return pd.DataFrame(rows).set_index("прогон")


def metric_table(
    runs: dict[Any, Run], metrics: list[str], group: str = "all"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Таблицы средних и бутстрэп-std: строки — метки прогонов, столбцы — метрики."""
    mean, std = (
        pd.DataFrame(
            {m: {label: run.metric(m, group)[i] for label, run in runs.items()} for m in metrics}
        )
        for i in (0, 1)
    )
    return mean, std


def pm(mean: pd.DataFrame, std: pd.DataFrame, digits: int = 3) -> pd.DataFrame:
    """Таблица строк «среднее ± std» для показа."""
    text = mean.round(digits).astype(str) + " ± " + std.round(digits).astype(str)
    return text.where(mean.notna(), "—")


def paired_bootstrap(
    a: pd.DataFrame, b: pd.DataFrame, metric: str, n: int = 1000, seed: int = 0
) -> dict[str, float]:
    """Разница `a − b` по общим вопросам с одной бутстрэп-выборкой вопросов для обоих
    прогонов: среднее, std и доля выборок, где `a` лучше."""
    pair = a.set_index("id")[[metric]].join(b.set_index("id")[[metric]], rsuffix="_b").dropna()
    diff = (pair[metric] - pair[f"{metric}_b"]).to_numpy(dtype=float)
    means = bootstrap_means(diff, n, seed)  # та же выборка вопросов для a и b
    return {"разница": diff.mean(), "std": means.std(), "доля выборок > 0": (means > 0).mean()}


def first_rank(mrr: pd.Series) -> pd.Series:
    """Ранг первого релевантного чанка из mrr@10 (NaN — в top-10 его нет)."""
    return (1 / mrr.where(mrr > 0)).round()


def hit_at(per_question: pd.DataFrame, k: int) -> float:
    """Hit@k из mrr@10 (релевантный чанк в top-k) для k ≤ 10."""
    return float((first_rank(per_question["mrr@10"]) <= k).mean())


def error_type(row: pd.Series) -> str:
    """Тип ошибки поиска по top-1: верно, чанк другой статьи или нужной статьи, но не той
    страницы (тип содержимого — `modality` — смотрится отдельно)."""
    if row["mrr@10"] == 1:
        return "верно (top-1)"
    top = row["top_files"]
    if not top or top[0] != row["source_file"]:
        return "не та статья"
    return "не та страница"


def file_confusion(per_question: pd.DataFrame, files: list[str], depth: int = 1) -> pd.DataFrame:
    """Матрица «нужная статья × найденная статья» по первым `depth` позициям `top_files`:
    найденные файлы не из `files` добавляются столбцами справа с предупреждением."""
    found = per_question.explode("top_files").groupby("id", sort=False).head(depth)
    found = found.dropna(subset=["top_files"])
    table = pd.crosstab(found["source_file"], found["top_files"])
    unknown = sorted(set(table.columns) - set(files))
    if unknown:
        print(f"ВНИМАНИЕ: найдены файлы не из списка документов корпуса: {', '.join(unknown)}")
    return table.reindex(columns=[*files, *unknown], fill_value=0)


def load_answers(runs_dir: Path, name: str) -> pd.DataFrame | None:
    """Ответы Ragas-прогона из `answers.jsonl` (с контекстами); `None`, если файла нет."""
    path = runs_dir / name / "answers.jsonl"
    if not path.exists():
        print(f"нет {path} — запустите scripts/run_experiments.sh ragas")
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    return pd.DataFrame([json.loads(line) for line in lines if line.strip()])


def judge_agreement(manual: dict[str, float], judge: pd.Series) -> pd.DataFrame:
    """Ручные оценки против оценок судьи (`judge` по `id`): разница и согласие по порогу 0.5."""
    table = pd.DataFrame({"вручную": pd.Series(manual, dtype=float)})
    table["судья"] = judge.reindex(table.index)
    table["|разница|"] = (table["вручную"] - table["судья"]).abs()
    agree = ((table["вручную"] >= 0.5) == (table["судья"] >= 0.5)).astype(float)
    table["согласие (порог 0.5)"] = agree.where(table["судья"].notna())
    return table
