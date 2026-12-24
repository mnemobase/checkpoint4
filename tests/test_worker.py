import pytest
from sqlalchemy import select

from app import worker
from app.models import Document
from rag.errors import DependencyUnavailable
from rag.indexing import IndexResult


def upload(harness):
    response = harness.client.post(
        "/documents", headers=harness.login(), files={"file": ("paper.pdf", b"worker-input")}
    )
    assert response.status_code == 201
    return response.json()["id"]


def test_worker_processes_one_document_and_updates_status(harness, monkeypatch):
    doc_id = upload(harness)
    monkeypatch.setattr(worker, "ping_url", lambda *_: True)

    def index(path, components, *, source_file):
        assert path.read_bytes() == b"worker-input"
        assert source_file == "paper.pdf"
        with harness.factory() as session:
            assert session.get(Document, doc_id).status == "processing"
        harness.index()
        return IndexResult(n_chunks=2, n_pages=2, seconds=0.5)

    monkeypatch.setattr(worker, "index_file", index)
    assert worker.run_once(harness.factory, harness.rag, harness.settings)
    with harness.factory() as session:
        doc = session.get(Document, doc_id)
        assert (doc.status, doc.n_chunks, doc.n_pages, doc.parse_seconds) == ("ready", 2, 2, 0.5)
    assert harness.rag.store.count() == 2
    assert worker.run_once(harness.factory, harness.rag, harness.settings) is False


def test_worker_requeues_dependency_failure(harness, monkeypatch):
    doc_id = upload(harness)
    monkeypatch.setattr(worker, "ping_url", lambda *_: False)
    with pytest.raises(DependencyUnavailable):
        worker.run_once(harness.factory, harness.rag, harness.settings)
    with harness.factory() as session:
        assert session.get(Document, doc_id).status == "pending"


def test_worker_marks_invalid_document_failed(harness, monkeypatch):
    doc_id = upload(harness)
    monkeypatch.setattr(worker, "ping_url", lambda *_: True)

    def invalid(*_args, **_kwargs):
        raise ValueError("bad document")

    monkeypatch.setattr(worker, "index_file", invalid)
    assert worker.run_once(harness.factory, harness.rag, harness.settings)
    with harness.factory() as session:
        doc = session.get(Document, doc_id)
        assert doc.status == "failed"
        assert "bad document" in doc.error


def test_worker_recovers_processing_after_restart(harness):
    upload(harness)
    with harness.factory() as session:
        doc = worker.claim_next_document(session)
        assert doc.status == "processing"
    with harness.factory() as session:
        assert worker.requeue_processing(session) == 1
        assert session.scalar(select(Document)).status == "pending"
