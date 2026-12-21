"""Описание сервиса для `/info`: модели, режимы поиска, датасет."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from app.schemas.info import DatasetInfo, InfoResponse, ModeInfo, ModelsInfo
from rag.config import Settings
from rag.search.retriever import MODES

DATASET_VERSION = 2
QUESTIONS_PATH = Path(__file__).resolve().parents[3] / "eval" / "questions.jsonl"


def _package_version() -> str:
    try:
        return version("rag-service")
    except PackageNotFoundError:
        return "0.1.0"


def _count_questions(path: Path) -> int:
    """Число непустых строк JSONL; нет файла — 0."""
    try:
        with path.open(encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
    except FileNotFoundError:
        return 0


def build_info(settings: Settings) -> InfoResponse:
    return InfoResponse(
        name="rag-service",
        description=(
            "Ответы на вопросы по корпусу документов с цитатами: гибридный поиск "
            "(BM25 + эмбеддинги + реранкер) и генерация ответа LLM по найденным фрагментам."
        ),
        version=_package_version(),
        models=ModelsInfo(
            llm=settings.llm.model,
            embedder=settings.embedder.model,
            reranker=settings.rerank.model,
            vision=settings.vision.model,
        ),
        modes=[ModeInfo(name=name, description=text) for name, text in MODES.items()],
        dataset=DatasetInfo(version=DATASET_VERSION, n_questions=_count_questions(QUESTIONS_PATH)),
    )
