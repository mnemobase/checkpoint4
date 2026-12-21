"""Эксперименты: список, метрики, сравнение режимов и запуск прогона в фоне."""

import json
import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import Experiment, ExperimentMetric
from app.schemas.experiments import CompareRow
from app.services.info import DATASET_VERSION
from app.services.runs_sync import metrics_from_summary
from rag.components import Components
from rag.errors import DependencyUnavailable
from rag.evaluation.experiment import METRICS, ExperimentConfig, evaluate, save_run
from rag.evaluation.ragas import METRICS as RAGAS_METRICS
from rag.search.augment import components_augmenter

COMPARABLE_METRICS = (*METRICS, *RAGAS_METRICS, "refusal_rate")

logger = logging.getLogger(__name__)


class ExperimentExists(Exception):
    """Имя эксперимента уже занято (в БД или каталогом в runs/)."""


class UnknownMetric(ValueError):
    """Метрики нет среди сохраняемых экспериментом."""


def experiment_metrics(
    session: Session, experiment_id: int, group: str | None
) -> list[ExperimentMetric]:
    """Метрики эксперимента (по группе, если задана), упорядоченные по группе и метрике."""
    stmt = select(ExperimentMetric).where(ExperimentMetric.experiment_id == experiment_id)
    if group is not None:
        stmt = stmt.where(ExperimentMetric.group == group)
    return list(session.scalars(stmt.order_by(ExperimentMetric.group, ExperimentMetric.metric)))


def compare(session: Session, metric: str, group: str) -> list[CompareRow]:
    """Значение метрики в группе у завершённых экспериментов, по убыванию."""
    if metric not in COMPARABLE_METRICS:
        allowed = ", ".join(COMPARABLE_METRICS)
        raise UnknownMetric(f"неизвестная метрика {metric!r}; допустимы: {allowed}")
    rows = session.execute(
        select(Experiment.name, Experiment.params, ExperimentMetric.value, ExperimentMetric.std)
        .join(ExperimentMetric, ExperimentMetric.experiment_id == Experiment.id)
        .where(
            Experiment.status == "done",
            ExperimentMetric.metric == metric,
            ExperimentMetric.group == group,
        )
        .order_by(ExperimentMetric.value.desc(), Experiment.id)
    )
    return [
        CompareRow(experiment=name, mode=params["mode"], value=value, std=std)
        for name, params, value, std in rows
    ]


def create_experiment(session: Session, cfg: ExperimentConfig, runs_dir: Path) -> Experiment:
    """Строка эксперимента в статусе pending. Каталог `runs/<name>` тоже занимает имя: удалённый
    из БД прогон вернулся бы при следующем старте API."""
    if (runs_dir / cfg.name).exists():
        raise ExperimentExists(cfg.name)
    exp = Experiment(
        name=cfg.name,
        params=cfg.model_dump(mode="json"),
        dataset_version=DATASET_VERSION,
        status="pending",
    )
    session.add(exp)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise ExperimentExists(cfg.name) from None
    return exp


def _update(factory: sessionmaker[Session], experiment_id: int, **fields: object) -> bool:
    """Обновляет поля эксперимента в отдельной сессии; False, если строку уже удалили."""
    with factory() as session:
        exp = session.get(Experiment, experiment_id)
        if exp is None:
            logger.warning("эксперимент %s удалён во время прогона", experiment_id)
            return False
        for key, value in fields.items():
            setattr(exp, key, value)
        session.commit()
        return True


def public_error(exc: Exception) -> str:
    """Текст ошибки для поля `error`: только тип, пути и адреса из сообщения остаются в логе."""
    name = type(exc).__name__
    return f"{name}: {exc.dependency}" if isinstance(exc, DependencyUnavailable) else name


def run_experiment_job(
    factory: sessionmaker[Session],
    experiment_id: int,
    cfg: ExperimentConfig,
    components_for: Callable[[str], Components],
    runs_dir: Path,
) -> None:
    """Фоновая задача: running → прогон → `runs/<name>` → метрики в БД → done; ошибка — failed."""
    if not _update(factory, experiment_id, status="running"):
        return
    try:
        components = components_for(cfg.collection)
        augmenter = components_augmenter(components, cfg.seed) if cfg.augment else None
        per_question, summary = evaluate(cfg, components.retriever, augmenter)
        path = save_run(cfg, per_question, summary, runs_dir)
        # created_at как в params.json: иначе sync_runs при старте счёл бы прогон перезаписанным
        params = json.loads((path / "params.json").read_text(encoding="utf-8"))
        _update(
            factory,
            experiment_id,
            status="done",
            metrics=metrics_from_summary(summary),
            created_at=datetime.fromisoformat(params["created_at"]),
        )
    except Exception as exc:
        logger.warning("эксперимент %s завершился ошибкой: %r", cfg.name, exc, exc_info=True)
        _update(factory, experiment_id, status="failed", error=public_error(exc))
