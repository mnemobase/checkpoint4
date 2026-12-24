from pathlib import Path
from urllib.parse import urlsplit

import httpx
from streamlit.testing.v1 import AppTest


def test_streamlit_login_opens_documents(monkeypatch):
    calls = []

    def respond(method, url, **kwargs):
        calls.append((method, url))
        body = (
            {"access_token": "test-token"}
            if url.endswith("/auth/token")
            else {"items": [], "total": 0}
        )
        return httpx.Response(200, json=body, request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "request", respond)
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "ui/app.py", default_timeout=10
    ).run()
    assert not app.exception
    app.text_input[0].set_value("admin")
    app.text_input[1].set_value("password123")
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["token"] == "test-token"
    assert app.title[0].value == "Документы"
    assert any(url.endswith("/documents") for _, url in calls)


def test_streamlit_question_displays_answer_and_sources(monkeypatch):
    calls = []

    def respond(method, url, **kwargs):
        calls.append(kwargs["json"])
        body = {
            "answer": "Ответ [1]",
            "latency_ms": 100,
            "sources": [
                {
                    "n": 1,
                    "source_file": "paper.pdf",
                    "page_start": 2,
                    "page_end": 2,
                    "text": "Фрагмент источника",
                }
            ],
        }
        return httpx.Response(200, json=body, request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "request", respond)
    app = AppTest.from_string("from ui.app import search\nsearch()", default_timeout=10).run()
    app.text_area[0].set_value("Что такое attention?")
    app.button[0].click().run()
    assert not app.exception
    assert calls == [{"question": "Что такое attention?"}]
    assert any(item.value == "Ответ [1]" for item in app.markdown)
    assert app.expander[0].label == "[1] paper.pdf, стр. 2"


def test_streamlit_expired_token_returns_to_login(monkeypatch):
    def respond(method, url, **kwargs):
        return httpx.Response(401, json={"detail": "Expired"}, request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "request", respond)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "ui/app.py", default_timeout=10)
    app.session_state["token"] = "expired"
    app.run()
    assert not app.exception
    assert len(app.text_input) == 2
    assert app.warning


def test_streamlit_registration_logs_in(harness, monkeypatch):
    def respond(method, url, **kwargs):
        kwargs.pop("timeout", None)
        response = harness.client.request(method, urlsplit(url).path, **kwargs)
        return httpx.Response(
            response.status_code,
            content=response.content,
            request=httpx.Request(method, url),
        )

    monkeypatch.setattr(httpx, "request", respond)
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "ui/app.py", default_timeout=10
    ).run()
    app.radio[0].set_value("Регистрация").run()
    app.text_input[0].set_value("new_reader")
    app.text_input[1].set_value("password123")
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert app.title[0].value == "Документы"
    token = app.session_state["token"]
    assert (
        harness.client.get("/history", headers={"Authorization": f"Bearer {token}"}).status_code
        == 200
    )


def test_streamlit_registration_rejects_duplicate_username(harness, monkeypatch):
    def respond(method, url, **kwargs):
        kwargs.pop("timeout", None)
        response = harness.client.request(method, urlsplit(url).path, **kwargs)
        return httpx.Response(
            response.status_code,
            content=response.content,
            request=httpx.Request(method, url),
        )

    monkeypatch.setattr(httpx, "request", respond)
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "ui/app.py", default_timeout=10
    ).run()
    app.radio[0].set_value("Регистрация").run()
    app.text_input[0].set_value("admin")
    app.text_input[1].set_value("password123")
    app.button[0].click().run()
    assert not app.exception
    assert app.error[0].value == "Имя пользователя уже занято"
    assert "token" not in app.session_state
