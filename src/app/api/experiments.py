"""Эксперименты поиска и сравнение режимов: список, метрики, запуск и удаление."""

from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, status

from app.db.models import Experiment, ExperimentMetric
from app.db.repositories import paginate
from app.deps import AdminUser, ComponentsForDep, SessionDep, SessionFactoryDep, SettingsDep, or_404
from app.schemas.experiments import (
    CompareRow,
    ExperimentOut,
    ExperimentPage,
    ExperimentStatus,
    MetricOut,
    ModelsResponse,
)
from app.services import experiments as service
from app.services.info import build_info
from rag.evaluation.experiment import ExperimentConfig
from rag.search.retriever import Mode

router = APIRouter(tags=["experiments"])
_NOT_FOUND = "Эксперимент не найден"


@router.get("/experiments", response_model=ExperimentPage)
def list_experiments(
    session: SessionDep,
    status_: Annotated[ExperimentStatus | None, Query(alias="status")] = None,
    mode: Mode | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    """Эксперименты (новые первыми) с фильтрами по статусу и режиму поиска."""
    conds = []
    if status_ is not None:
        conds.append(Experiment.status == status_)
    if mode is not None:
        conds.append(Experiment.params["mode"].as_string() == mode)
    return paginate(session, Experiment, conds, limit, offset)


@router.get(
    "/experiments/{experiment_id}/metrics",
    response_model=list[MetricOut],
    responses={404: {"description": _NOT_FOUND}},
)
def experiment_metrics(
    experiment_id: int,
    session: SessionDep,
    group: Annotated[
        str | None, Query(description="all, paper:<файл> или modality:<модальность>")
    ] = None,
) -> list[ExperimentMetric]:
    """Метрики эксперимента: все группы или одна (`group`)."""
    or_404(session.get(Experiment, experiment_id), _NOT_FOUND)
    return service.experiment_metrics(session, experiment_id, group)


@router.post(
    "/experiments",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=ExperimentOut,
    responses={409: {"description": "Эксперимент с таким именем уже есть"}},
)
def create_experiment(
    cfg: ExperimentConfig,
    background: BackgroundTasks,
    _admin: AdminUser,
    session: SessionDep,
    factory: SessionFactoryDep,
    settings: SettingsDep,
    components_for: ComponentsForDep,
) -> Experiment:
    """Ставит retrieval-эксперимент (статус pending) и запускает его в фоне (только
    администратор). Результат — в `runs/<name>` и в метриках эксперимента."""
    if cfg.kind != "retrieval":
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "Через API запускаются только retrieval-эксперименты; Ragas — командой "
            "`python -m rag.cli ragas`",
        )
    runs = settings.paths.runs
    try:
        exp = service.create_experiment(session, cfg, runs)
    except service.ExperimentExists:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Эксперимент {cfg.name} уже есть") from None
    background.add_task(service.run_experiment_job, factory, exp.id, cfg, components_for, runs)
    return exp


@router.delete(
    "/experiments/{experiment_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={404: {"description": _NOT_FOUND}},
)
def delete_experiment(
    experiment_id: int,
    _admin: AdminUser,
    session: SessionDep,
) -> None:
    """Удаляет эксперимент и его метрики (только администратор).

    Каталог `runs/<name>` не удаляется: при следующем старте API прогон будет импортирован
    снова, если каталог ещё на месте (имя остаётся занятым для `POST /experiments`)."""
    session.delete(or_404(session.get(Experiment, experiment_id), _NOT_FOUND))
    session.commit()


@router.get("/models", response_model=ModelsResponse)
def models(settings: SettingsDep) -> ModelsResponse:
    """Режимы поиска и модели сервиса."""
    info = build_info(settings)
    return ModelsResponse(modes=info.modes, models=info.models)


@router.get(
    "/models/compare",
    response_model=list[CompareRow],
    responses={400: {"description": "Неизвестная метрика"}},
)
def compare_models(
    session: SessionDep,
    metric: str = "mrr@10",
    group: str = "all",
) -> list[CompareRow]:
    """Метрика в группе по завершённым экспериментам, от лучшего к худшему."""
    try:
        return service.compare(session, metric, group)
    except service.UnknownMetric as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
