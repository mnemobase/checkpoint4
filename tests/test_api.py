import pytest
from sqlalchemy import select

from app.models import Document
from app.routes import info
from rag.errors import DependencyUnavailable


def test_info_and_removed_routes(harness):
    response = harness.client.get("/info")
    assert response.status_code == 200
    assert response.json()["models"]["ocr"] is True
    assert harness.calls == []
    paths = harness.client.get("/openapi.json").json()["paths"]
    assert not any(
        path in paths for path in ["/experiments", "/models", "/models/compare", "/retrieve"]
    )
    assert "/forward" in paths


@pytest.mark.parametrize(
    "body",
    [
        {"question": " "},
        {"question": "attention", "k": 0},
        {"question": "attention", "mode": "dense"},
    ],
)
def test_validation(harness, body):
    assert harness.client.post("/forward", headers=harness.login(), json=body).status_code == 422


def test_jwt_protection(harness):
    for method, path in [
        ("post", "/forward"),
        ("get", "/history"),
        ("delete", "/history"),
        ("get", "/stats"),
        ("get", "/documents"),
    ]:
        response = getattr(harness.client, method)(path)
        assert response.status_code == 401
    assert (
        harness.client.get("/history", headers={"Authorization": "Bearer broken"}).status_code
        == 401
    )
    assert (
        harness.client.post(
            "/auth/token", data={"username": "admin", "password": "wrong"}
        ).status_code
        == 401
    )


def test_hybrid_reranker_answer_history_stats_and_delete(harness):
    harness.index()
    headers = harness.login()
    response = harness.client.post(
        "/forward", headers=headers, json={"question": "How does attention work?", "k": 1}
    )
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["answer"] == "Attention uses scaled dot products [1]."
    assert answer["sources"][0]["page_start"] == 2
    assert len(answer["sources"]) == 1
    assert answer["tokens_in"] == 30
    assert answer["tokens_out"] == 10
    assert harness.calls == ["/v1/embeddings", "/v1/rerank", "/v1/chat/completions"]
    history = harness.client.get("/history", headers=headers).json()
    assert history["total"] == 1
    assert history["items"][0]["id"] == answer["id"]
    stats = harness.client.get("/stats", headers=headers).json()
    assert stats["total"] == 1
    assert stats["refused"] == 0
    assert stats["latency_ms"]["p50"] == answer["latency_ms"]
    assert harness.client.delete("/history", headers=headers).json() == {"deleted": 1}
    assert harness.client.get("/history", headers=headers).json()["total"] == 0
    assert harness.client.get("/stats", headers=headers).json()["latency_ms"] == {
        "p50": 0.0,
        "p90": 0.0,
        "p99": 0.0,
    }


def test_empty_index_avoids_models(harness):
    response = harness.client.post(
        "/forward", headers=harness.login(), json={"question": "Anything?"}
    )
    assert response.status_code == 200
    assert response.json()["refused"] is True
    assert response.json()["sources"] == []
    assert harness.calls == []


def test_upload_queue_dedup_validation_and_delete(harness):
    headers = harness.login()
    response = harness.client.post(
        "/documents", headers=headers, files={"file": ("paper.pdf", b"pdf-content")}
    )
    assert response.status_code == 201
    doc = response.json()
    assert doc["status"] == "pending"
    with harness.factory() as session:
        row = session.scalar(select(Document))
        assert row is not None
        path = harness.settings.paths.uploads / f"{row.sha256}.pdf"
    assert path.read_bytes() == b"pdf-content"
    assert (
        harness.client.get(f"/documents/{doc['id']}", headers=headers).json()["status"] == "pending"
    )
    duplicate = harness.client.post(
        "/documents", headers=headers, files={"file": ("renamed.pdf", b"pdf-content")}
    )
    assert duplicate.status_code == 409
    assert path.exists()
    assert harness.client.get("/documents", headers=headers).json()["total"] == 1
    assert (
        harness.client.post(
            "/documents", headers=headers, files={"file": ("empty.pdf", b"")}
        ).status_code
        == 400
    )
    assert (
        harness.client.post(
            "/documents", headers=headers, files={"file": ("script.exe", b"x")}
        ).status_code
        == 400
    )
    assert (
        harness.client.post(
            "/documents", headers=headers, files={"file": ("large.pdf", b"x" * (1024 * 1024 + 1))}
        ).status_code
        == 413
    )
    assert harness.client.get("/documents/999", headers=headers).status_code == 404
    assert harness.client.delete(f"/documents/{doc['id']}", headers=headers).status_code == 204
    assert not path.exists()


def test_user_scope_and_admin_protection(harness):
    admin = harness.login()
    harness.client.post("/forward", headers=admin, json={"question": "Admin question"})
    registration = harness.client.post(
        "/auth/register", json={"username": "reader", "password": "password123"}
    )
    assert registration.status_code == 201
    reader = harness.login("reader")
    assert harness.client.get("/history", headers=reader).json()["total"] == 0
    assert harness.client.get("/stats", headers=reader).json()["total"] == 0
    assert harness.client.delete("/documents/999", headers=reader).status_code == 403
    assert harness.client.delete("/history", headers=reader).json()["deleted"] == 0
    assert harness.client.get("/history", headers=admin).json()["total"] == 1


def test_unavailable_models_return_503(harness, monkeypatch):
    harness.index()

    def unavailable(*_args, **_kwargs):
        raise DependencyUnavailable("embed", "offline")

    monkeypatch.setattr(harness.rag.embedder, "embed_query", unavailable)
    response = harness.client.post(
        "/forward", headers=harness.login(), json={"question": "attention"}
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "недоступен сервис: embed"


def test_health_ignores_disabled_vision(harness, monkeypatch):
    harness.settings.vision.enabled = False
    urls = []

    def ping(url):
        urls.append(url)
        return True

    monkeypatch.setattr(info, "ping_url", ping)
    response = harness.client.get("/health")
    assert response.status_code == 200
    assert response.json()["checks"]["vision"] is True
    assert harness.settings.vision.url not in urls
    monkeypatch.setattr(info, "ping_url", lambda _: False)
    assert harness.client.get("/health").status_code == 503
