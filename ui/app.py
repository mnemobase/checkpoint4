"""Минимальный Streamlit: загрузка документов и ответы с источниками."""

import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8080")
STATUS = {
    "pending": "в очереди",
    "processing": "обрабатывается",
    "ready": "готов",
    "failed": "ошибка",
}


def request(method: str, path: str, **kwargs: Any) -> Any:
    token = st.session_state.get("token")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        response = httpx.request(method, f"{API_URL}{path}", headers=headers, timeout=600, **kwargs)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 401:
            st.session_state.clear()
            st.session_state.auth_error = (
                "Неверный логин/пароль или срок токена истёк. Войдите снова."
            )
            st.rerun()
        else:
            try:
                detail = exc.response.json().get("detail", "Ошибка запроса")
            except ValueError:
                detail = "Сервис вернул ошибку. Повторите запрос позже."
            st.error(detail if isinstance(detail, str) else "Проверьте заполнение полей формы.")
        st.stop()
    except httpx.RequestError:
        st.error("Нет связи с API. Повторите запрос позже.")
        st.stop()
    return response.json() if response.content else None


def documents() -> None:
    st.title("Документы")
    st.caption("Загрузите файл и дождитесь статуса «готов». Документы образуют общий корпус.")
    with st.form("upload", clear_on_submit=True):
        file = st.file_uploader("Документ", type=["pdf", "docx", "pptx", "html", "md", "txt"])
        submit = st.form_submit_button("Загрузить")
    if submit and file is not None:
        result = request("POST", "/documents", files={"file": (file.name, file.getvalue())})
        st.success(f"Документ #{result['id']} принят в очередь.")
    document_list()


@st.fragment(run_every="3s")
def document_list() -> None:
    offset = st.session_state.get("document_offset", 0)
    page = request("GET", "/documents", params={"limit": 100, "offset": offset})
    if not page["items"]:
        st.info("Документов пока нет.")
        return
    for doc in page["items"]:
        st.write(f"**#{doc['id']} {doc['filename']}** — {STATUS[doc['status']]}")
        if doc["status"] == "ready":
            st.caption(f"Страниц: {doc['n_pages']}; фрагментов: {doc['n_chunks']}")
        if doc["error"]:
            st.error(doc["error"])
    st.caption(f"Всего документов: {page['total']}. Статусы обновляются каждые 3 секунды.")
    previous, following = st.columns(2)
    if previous.button("Назад", disabled=offset == 0):
        st.session_state.document_offset = max(0, offset - 100)
        st.rerun()
    if following.button("Далее", disabled=offset + 100 >= page["total"]):
        st.session_state.document_offset = offset + 100
        st.rerun()


def search() -> None:
    st.title("Вопросы по документам")
    st.caption("Поиск по всему готовому корпусу. Каждый вопрос обрабатывается независимо.")
    with st.form("question"):
        question = st.text_area("Ваш вопрос", max_chars=2000)
        submit = st.form_submit_button("Найти ответ")
    if submit:
        if not question.strip():
            st.warning("Введите вопрос.")
            return
        with st.spinner("Ищу фрагменты и готовлю ответ…"):
            st.session_state.answer = request("POST", "/forward", json={"question": question})
    result = st.session_state.get("answer")
    if result:
        st.write(result["answer"])
        for source in result["sources"]:
            pages = str(source["page_start"] or "не указана")
            if source["page_end"] and source["page_end"] != source["page_start"]:
                pages += f"–{source['page_end']}"
            with st.expander(f"[{source['n']}] {source['source_file']}, стр. {pages}"):
                st.write(source["text"])
        st.caption(f"Время ответа: {result['latency_ms'] / 1000:.1f} с")


def main() -> None:
    st.set_page_config(page_title="RAG по документам")
    if notice := st.session_state.pop("auth_error", None):
        st.warning(notice)
    with st.sidebar:
        if not st.session_state.get("token"):
            registering = st.radio("Учётная запись", ["Вход", "Регистрация"]) == "Регистрация"
            with st.form("login"):
                username = st.text_input("Пользователь")
                password = st.text_input("Пароль", type="password")
                if registering:
                    st.caption("Логин: 3–32 символа a–z, 0–9 или _. Пароль: не менее 8 символов.")
                if st.form_submit_button("Зарегистрироваться" if registering else "Войти"):
                    if registering:
                        request(
                            "POST",
                            "/auth/register",
                            json={"username": username, "password": password},
                        )
                    token = request(
                        "POST", "/auth/token", data={"username": username, "password": password}
                    )
                    st.session_state.token = token["access_token"]
                    st.rerun()
        elif st.button("Выйти"):
            st.session_state.clear()
            st.rerun()
    if not st.session_state.get("token"):
        st.info("Войдите или зарегистрируйтесь в боковой панели.")
        st.stop()
    st.navigation([st.Page(documents, title="Документы"), st.Page(search, title="Вопросы")]).run()


if __name__ == "__main__":
    main()
