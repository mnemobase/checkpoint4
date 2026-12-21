"""Интерфейс RAG-сервиса на Streamlit: вход и вкладки поверх HTTP API.

Запуск: `streamlit run ui/app.py` (адрес API — переменная окружения `API_URL`)."""

import sys
from collections.abc import Callable
from html import escape
from pathlib import Path

# `streamlit run ui/app.py` кладёт в sys.path только каталог ui/; пакету `ui` нужен корень.
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st  # noqa: E402

from ui import session, theme  # noqa: E402
from ui.api_client import ApiError  # noqa: E402
from ui.tabs import chat, compare, documents, history, metrics  # noqa: E402

TITLE = "Вопросы по документам"


def render_header(info: dict | None) -> None:
    description = escape(info["description"]) if info else ""
    theme.html(f'<div class="rg-head"><h1>{TITLE}</h1><p>{description}</p></div>')


def render_login() -> None:
    _, center, _ = st.columns([1, 1.3, 1])
    with center:
        render_header(session.service_info())
        theme.show_meta([theme.mode_chip(m["name"]) for m in session.modes()])
        notice = st.session_state.pop("notice", None)
        if notice:
            st.warning(notice)
        with st.form("login"):
            username = st.text_input("Имя пользователя", autocomplete="username")
            password = st.text_input("Пароль", type="password", autocomplete="current-password")
            submitted = st.form_submit_button("Войти", type="primary", width="stretch")
        if submitted:
            _login(username, password)
        with st.expander("Нет аккаунта? Зарегистрироваться"):
            render_register()


def _login(username: str, password: str) -> None:
    if not username or not password:
        st.error("Введите имя пользователя и пароль.")
        return
    try:
        token = session.client().login(username, password)
    except ApiError as err:
        if err.status == 401:  # неверный пароль — не «истёкшая сессия»
            st.error(err.detail)
        else:
            session.show_error(err)
        return
    session.sign_in(token, username)
    st.rerun()


def render_register() -> None:
    with st.form("register"):
        username = st.text_input(
            "Имя пользователя", help="3–32 символа: строчные латинские буквы, цифры, «_»"
        )
        password = st.text_input("Пароль", type="password", help="Не короче 8 символов")
        submitted = st.form_submit_button("Создать аккаунт и войти")
    if submitted and session.call(session.client().register, username, password) is not None:
        _login(username, password)


def render_sidebar(info: dict | None) -> None:
    with st.sidebar:
        role = "администратор" if session.is_admin() else "пользователь"
        st.markdown(f"**{st.session_state.get('username', '')}**  \n{role}")
        if st.button("Выйти", width="stretch"):
            session.sign_out()
            st.rerun()
        st.divider()
        st.markdown("**Режимы поиска**")
        for mode in session.modes():
            theme.html(theme.mode_chip(mode["name"]))
            st.caption(mode["description"])
        if info:
            st.divider()
            models = info["models"]
            st.markdown("**Модели**")
            st.caption(
                f"LLM: {models['llm']}  \nЭмбеддер: {models['embedder']}  \n"
                f"Реранкер: {models['reranker']}  \nOCR: {models['vision']}"
            )


def render_main() -> None:
    info = session.service_info()
    render_sidebar(info)
    render_header(info)
    modes = session.modes()
    if not modes:
        st.info("Список режимов поиска недоступен: API не отвечает. Обновите страницу позже.")
        return
    api = session.client()
    renders: dict[str, Callable[[], None]] = {
        "Чат": lambda: chat.render(api, modes),
        "Сравнение": lambda: compare.render(api, modes),
        "Документы": lambda: documents.render(api),
        "Метрики": lambda: metrics.render(api),
        "История": lambda: history.render(api, modes),
    }
    tabs = st.tabs(list(renders), key="tab", on_change="rerun")
    for tab, render in zip(tabs, renders.values(), strict=True):
        if tab.open:
            with tab:
                render()


def main() -> None:
    st.set_page_config(page_title=TITLE, layout="wide")
    theme.inject_css()
    if st.session_state.get("token"):
        render_main()
    else:
        render_login()


main()
