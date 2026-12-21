"""Вкладка «Сравнение»: один вопрос — четыре режима поиска рядом, по желанию с ответами."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from html import escape
from typing import Any

import streamlit as st

from ui import session, theme
from ui.api_client import ApiClient, ApiError
from ui.tabs import chat

Outcome = dict[str, Any] | ApiError


def run_all(
    fn: Callable[[str, str, int], dict[str, Any]], question: str, modes: list[str], k: int
) -> dict[str, Outcome]:
    """Параллельные вызовы `fn` для всех режимов; ошибка режима не мешает остальным."""

    def one(mode: str) -> Outcome:
        try:
            return fn(question, mode, k)
        except ApiError as err:
            return err

    with ThreadPoolExecutor(max_workers=len(modes)) as pool:
        outcomes = dict(zip(modes, pool.map(one, modes), strict=True))
    for outcome in outcomes.values():
        if isinstance(outcome, ApiError) and outcome.status == 401:
            session.show_error(outcome)  # сессия закончилась — возврат ко входу
    return outcomes


def render_hits(hits: list[dict[str, Any]]) -> None:
    if not hits:
        theme.show_empty("Ничего не найдено.")
        return
    blocks = []
    for hit in hits:
        pages = theme.fmt_pages(hit["page_start"], hit["page_end"])
        blocks.append(
            '<div class="rg-hit">'
            f'<span class="rg-hit-score">{hit["score"]:.3f}</span>'
            f'<span class="rg-hit-src">{escape(hit["source_file"])}</span>, {pages}'
            f'<div class="rg-hit-text">{escape(theme.snippet(hit["text"], 220))}</div>'
            "</div>"
        )
    theme.html("".join(blocks))


def render_column(mode: dict[str, str], state: dict[str, Any], index: int) -> None:
    name = mode["name"]
    with st.container(key=f"col-{name}"):
        theme.html(theme.mode_chip(name))
        theme.html(f'<div class="rg-col-desc">{escape(mode["description"])}</div>')
        found = state["retrieve"].get(name)
        if isinstance(found, ApiError):
            session.show_error(found)
        elif found is not None:
            theme.html(f'<div class="rg-latency">{theme.fmt_ms(found["latency_ms"])}</div>')
            st.caption("время поиска")
            render_hits(found["hits"])
        answer = state.get("forward", {}).get(name)
        if isinstance(answer, ApiError):
            session.show_error(answer)
        elif answer is not None:
            st.markdown("**Ответ**")
            chat.render_answer(answer, 1000 + index, show_mode=False)


def render(api: ApiClient, modes: list[dict[str, str]]) -> None:
    names = [m["name"] for m in modes]
    with st.form("compare_form"):
        question = st.text_input("Вопрос", placeholder="Один вопрос — поиск во всех режимах")
        cols = st.columns([1, 3], vertical_alignment="bottom")
        k = cols[0].number_input("Фрагментов (k)", 1, 20, 5)
        search = cols[1].form_submit_button("Сравнить режимы", type="primary")
    if search and question.strip():
        with st.spinner("Ищу во всех режимах…"):
            outcomes = run_all(api.retrieve, question.strip(), names, int(k))
        st.session_state["compare"] = {
            "question": question.strip(),
            "k": int(k),
            "retrieve": outcomes,
        }
    elif search:
        st.error("Введите вопрос.")

    state = st.session_state.get("compare")
    if not state:
        theme.show_empty(
            "Результаты поиска появятся здесь в четырёх колонках, "
            "по одной на режим. Ответы LLM можно сгенерировать следом."
        )
        return

    st.markdown(f"Вопрос: **{state['question']}**")
    if st.button("Сгенерировать ответы", help="Вызывает /forward в каждом режиме"):
        with st.spinner("Генерирую ответы во всех режимах…"):
            state["forward"] = run_all(api.forward, state["question"], names, state["k"])

    for index, (column, mode) in enumerate(zip(st.columns(len(modes)), modes, strict=True)):
        with column:
            render_column(mode, state, index)
