"""Схемы экспериментов и сравнения режимов поиска."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.schemas.info import ModeInfo, ModelsInfo
from rag.evaluation.experiment import RunParams
from rag.search.retriever import Mode

ExperimentStatus = Literal["pending", "running", "done", "failed"]


class ExperimentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    params: RunParams
    dataset_version: int
    status: ExperimentStatus
    error: str | None
    created_at: datetime


class ExperimentPage(BaseModel):
    items: list[ExperimentOut]
    total: int
    limit: int
    offset: int


class MetricOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    metric: str
    group: str
    value: float
    std: float | None


class CompareRow(BaseModel):
    experiment: str
    mode: Mode
    value: float
    std: float | None


class ModelsResponse(BaseModel):
    modes: list[ModeInfo]
    models: ModelsInfo
