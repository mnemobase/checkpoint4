import json
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

import httpx
import openai
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client import models as qm
from sqlalchemy.orm import Session, sessionmaker

from app.database import make_engine, make_session_factory
from app.main import create_app
from app.settings import AppSettings
from rag.config import LLMSettings, PathsSettings, Settings
from rag.retrieval import RAG, VectorStore
from rag.types import Chunk


@dataclass
class Harness:
    client: TestClient
    rag: RAG
    factory: sessionmaker[Session]
    settings: Settings
    calls: list[str]

    def login(self, username="admin", password="password123") -> dict[str, str]:
        response = self.client.post(
            "/auth/token", data={"username": username, "password": password}
        )
        assert response.status_code == 200
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    def index(self) -> None:
        chunks = [
            Chunk(
                chunk_id=f"paper:{i}",
                doc_id="paper",
                source_file="paper.pdf",
                idx=i,
                text=text,
                context_text=text,
                headings=["Attention"],
                page_start=i + 1,
                page_end=i + 1,
                n_tokens=20,
            )
            for i, text in enumerate(["Distractor passage.", "Attention uses scaled dot products."])
        ]
        self.rag.store.ensure(2)
        self.rag.store.upsert(
            chunks, [[1.0, 0.0], [1.0, 0.0]], [qm.SparseVector(indices=[1], values=[1.0])] * 2
        )


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    url = f"sqlite:///{tmp_path / 'service.db'}"
    migration = Config("alembic.ini")
    migration.attributes["configure_logger"] = False
    migration.cmd_opts = Namespace(x=[f"url={url}"])
    command.upgrade(migration, "head")
    engine = make_engine(url)
    factory = make_session_factory(engine)
    settings = Settings(
        llm=LLMSettings(base_url="http://models/v1", model="test-llm"),
        paths=PathsSettings(
            documents=tmp_path / "documents",
            uploads=tmp_path / "uploads",
            parsed=tmp_path / "parsed",
        ),
    )
    app_settings = AppSettings(
        database_url=url,
        jwt_secret="test-secret-" * 4,
        admin_username="admin",
        admin_password="password123",
        max_upload_mb=1,
    )
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    rag = RAG(settings)
    rag.store.client.close()
    rag.store = VectorStore(QdrantClient(":memory:"), "test_chunks")
    calls: list[str] = []

    def models(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        payload = json.loads(request.content)
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": i, "embedding": [1.0, 0.0]}
                        for i, _ in enumerate(payload["input"])
                    ]
                },
            )
        if request.url.path.endswith("/rerank"):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": i, "relevance_score": 0.9 if "scaled" in doc else 0.1}
                        for i, doc in enumerate(payload["documents"])
                    ]
                },
            )
        assert request.url.path.endswith("/chat/completions")
        assert "scaled dot products" in payload["messages"][1]["content"]
        assert "Distractor" not in payload["messages"][1]["content"]
        return httpx.Response(
            200,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 0,
                "model": "test-llm",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Attention uses scaled dot products [1].",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
            },
        )

    transport = httpx.MockTransport(models)
    rag.embedder.client.close()
    rag.reranker.client.close()
    rag.embedder.client = httpx.Client(base_url="http://models/v1", transport=transport)
    rag.reranker.client = httpx.Client(base_url="http://models/v1", transport=transport)
    rag.answerer.llm.client.close()
    rag.answerer.llm.client = openai.OpenAI(
        api_key="test-key",
        base_url="http://models/v1",
        max_retries=2,
        http_client=httpx.Client(transport=transport),
    )
    monkeypatch.setattr(
        rag.bm25, "encode_query", lambda _: qm.SparseVector(indices=[1], values=[1.0])
    )
    monkeypatch.setattr(
        rag.bm25,
        "encode_documents",
        lambda texts: [qm.SparseVector(indices=[1], values=[1.0])] * len(texts),
    )
    app = create_app(app_settings, rag, factory, settings)
    with TestClient(app) as client:
        yield Harness(client, rag, factory, settings, calls)
    engine.dispose()
