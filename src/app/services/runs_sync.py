"""Импорт сохранённых прогонов `runs/<name>/` в таблицы `experiments` и `experiment_metrics`."""

import json
import logging
import math
from datetime import datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Experiment, ExperimentMetric, as_utc
from app.services.info import DATASET_VERSION
from rag.evaluation.experiment import RunParams

logger = logging.getLogger(__name__)
_SUMMARY_COLUMNS = {"metric", "group", "value", "std"}
_RUN_EXTRAS = ("created_at", "n_questions")


def metrics_from_summary(summary: pd.DataFrame) -> list[ExperimentMetric]:
    """Строки summary → метрики эксперимента; строки без значения (NaN) пропускаются."""
    missing = _SUMMARY_COLUMNS - set(summary.columns)
    if missing:
        raise ValueError(f"в summary нет столбцов: {', '.join(sorted(missing))}")
    result = []
    for row in summary.itertuples(index=False):
        value, std = float(row.value), float(row.std)
        if math.isnan(value):
            continue
        result.append(
            ExperimentMetric(
                metric=str(row.metric),
                group=str(row.group),
                value=value,
                std=None if math.isnan(std) else std,
            )
        )
    return result


def _load_run(run_dir: Path) -> Experiment:
    """Эксперимент (status=done) с метриками из каталога прогона."""
    raw = json.loads((run_dir / "params.json").read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("params.json — не объект")
    created = raw.get("created_at")
    cfg = RunParams.model_validate({k: v for k, v in raw.items() if k not in _RUN_EXTRAS})
    exp = Experiment(
        name=cfg.name,
        params=cfg.model_dump(mode="json", exclude_none=True),
        dataset_version=DATASET_VERSION,
        status="done",
        metrics=metrics_from_summary(pd.read_csv(run_dir / "summary.csv")),
    )
    if isinstance(created, str):
        exp.created_at = as_utc(datetime.fromisoformat(created))
    return exp


def _replace(old: Experiment, new: Experiment) -> None:
    """Переносит в строку БД параметры, метрики и время прогона из `runs/`."""
    for field in ("params", "dataset_version", "status", "error", "created_at"):
        setattr(old, field, getattr(new, field))
    metrics = list(new.metrics)
    new.metrics = []
    old.metrics = metrics


def sync_runs(session: Session, runs_dir: Path) -> int:
    """Импортирует прогоны `runs/`; возвращает число добавленных и обновлённых строк.

    Если у прогона в БД другой `created_at` (перезаписан через `--overwrite`), параметры и метрики
    заменяются. Каталоги на `_` и `.` (кэши) не прогоны; битые прогоны пропускаются."""
    if not runs_dir.is_dir():
        return 0
    known = {e.name: e for e in session.scalars(select(Experiment))}
    changed = 0
    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        if run_dir.name.startswith(("_", ".")):
            continue
        try:
            exp = _load_run(run_dir)
        except (OSError, ValueError) as exc:  # ValidationError и ошибки CSV — тоже ValueError
            logger.warning("прогон %s пропущен: %s", run_dir.name, exc)
            continue
        old = known.get(exp.name)
        if old is None:
            session.add(exp)
            known[exp.name] = exp
        elif exp.created_at is not None and as_utc(old.created_at) != exp.created_at:
            logger.info(
                "прогон %s перезаписан в runs/ (created_at %s → %s): метрики в БД заменены",
                exp.name,
                old.created_at,
                exp.created_at,
            )
            _replace(old, exp)
        else:
            continue
        changed += 1
    session.commit()
    return changed
