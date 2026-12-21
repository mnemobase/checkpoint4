"""Настройки сервиса: init -> переменные окружения RAG_<СЕКЦИЯ>__<КЛЮЧ> -> config.yaml."""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

_QUERY_TEMPLATE = "Instruct: Given a question, retrieve passages that answer it\nQuery: {query}"
_VISION_PROMPT = (
    "Describe this image. If it is a chart, diagram or table, "
    "say what it shows, name its axes or parts and give the key values and trends. "
    "Transcribe the visible text verbatim in its original language. Be factual and concise."
)


class _Section(BaseModel):
    """Базовая секция: неизвестные ключи запрещены (опечатки в config.yaml)."""

    model_config = ConfigDict(extra="forbid")


class LLMSettings(_Section):
    base_url: str
    model: str
    api_key_env: str = "LLM_API_KEY"
    temperature: float = 0.1
    timeout_s: float = 360
    requests_per_minute: int = 50
    retry_deadline_s: float = 600
    # одновременных запросов при оценке (ответы и судья Ragas); частоту держит requests_per_minute
    concurrency: int = Field(default=8, ge=1)


class EmbedderSettings(_Section):
    url: str = "http://localhost:8001/v1"
    model: str = "mradermacher/Qwen3-Embedding-0.6B-GGUF:Q8_0"
    doc_template: str = "{text}"
    query_template: str = _QUERY_TEMPLATE


class RerankSettings(_Section):
    url: str = "http://localhost:8002/v1"
    model: str = "gorse-io/Qwen3-Reranker-0.6B-GGUF:Q8_0"
    candidates: int = 15


class VisionSettings(_Section):
    enabled: bool = True
    url: str = "http://localhost:8003/v1"
    model: str = "prithivMLmods/Xiaomi-OCR-0-GGUF:Q6_K"
    max_tokens: int = 400
    prompt: str = _VISION_PROMPT
    # маленькие VLM на temperature 0 зацикливаются; presence_penalty — рекомендация Qwen3-VL
    params: dict[str, float] = {"temperature": 0.0, "presence_penalty": 1.5}
    timeout_s: float = 300
    concurrency: int = 1
    min_area: float = 0.05


class QdrantSettings(_Section):
    url: str = "http://localhost:6333"
    api_key_env: str = "QDRANT_API_KEY"
    collection: str = "chunks_512"


class ChunkingSettings(_Section):
    chunk_size: int = 512


class RetrievalSettings(_Section):
    k: int = 8
    context_tokens: int = 12000


class ParsingSettings(_Section):
    ocr: bool = False
    page_window: int = 20
    extensions: list[str] = ["pdf", "docx", "pptx", "html", "md", "txt"]

    @property
    def suffixes(self) -> set[str]:
        """Допустимые расширения в виде `.pdf`."""
        return {f".{e.lower().lstrip('.')}" for e in self.extensions}


class PathsSettings(_Section):
    documents: Path = Path("data/documents")
    parsed: Path = Path("data/parsed")
    uploads: Path = Path("data/uploads")
    runs: Path = Path("runs")


class Settings(BaseSettings):
    """Корневые настройки; config.yaml читается из текущего каталога."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_nested_delimiter="__",
        yaml_file="config.yaml",
        extra="forbid",
    )

    llm: LLMSettings
    embedder: EmbedderSettings = EmbedderSettings()
    rerank: RerankSettings = RerankSettings()
    vision: VisionSettings = VisionSettings()
    qdrant: QdrantSettings = QdrantSettings()
    chunking: ChunkingSettings = ChunkingSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    parsing: ParsingSettings = ParsingSettings()
    paths: PathsSettings = PathsSettings()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Приоритет: init -> env -> config.yaml."""
        return (init_settings, env_settings, YamlConfigSettingsSource(settings_cls))


@lru_cache
def get_settings() -> Settings:
    """Настройки процесса; ключи API подхватываются из `.env`."""
    load_dotenv()
    return Settings()  # type: ignore[call-arg]  # llm приходит из config.yaml
