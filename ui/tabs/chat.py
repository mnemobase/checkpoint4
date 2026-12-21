"""Вкладка «Чат»: вопрос, режим поиска, ответ с раскрывающимися источниками."""

from html import escape
from typing import Any

import streamlit as st

from ui import session, theme
from ui.api_client import ApiClient


def render_sources(sources: list[dict[str, Any]]) -> None:
    for src in sources:
        pages = theme.fmt_pages(src["page_start"], src["page_end"])
        label = f"[{src['n']}] {src['source_file']}, {pages}, оценка {src['score']:.3f}"
        with st.expander(label):
            st.markdown(src["text"])


def render_meta(result: dict[str, Any], show_mode: bool) -> None:
    parts = [theme.mode_chip(result["mode"])] if show_mode else []
    parts += [
        f"<span>k = {result['k']}</span>",
        f"<span>{theme.fmt_ms(result['latency_ms'])}</span>",
        f"<span>токены: {result['tokens_in']} на входе, {result['tokens_out']} на выходе</span>",
    ]
    theme.show_meta(parts)


def render_answer(result: dict[str, Any], index: int, show_mode: bool = True) -> None:
    """Ответ: отказ — приглушённой рамкой, иначе книжным шрифтом с линией цвета режима."""
    if result["refused"]:
        theme.html(f'<div class="rg-refused">{escape(result["answer"])}</div>')
    else:
        with st.container(key=f"ans-{result['mode']}-{index}"):
            st.markdown(result["answer"])
    render_meta(result, show_mode)
    if result["sources"]:
        st.caption(f"Источники: {len(result['sources'])}")
        render_sources(result["sources"])


def render_conversation(turns: list[dict[str, Any]]) -> None:
    if not turns:
        theme.show_empty(
            "Задайте вопрос по загруженным документам. "
            "Ответ придёт с номерами ссылок [n] на найденные фрагменты."
        )
    for i, turn in enumerate(turns):
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(turn["question"])
        with st.chat_message("assistant", avatar=":material/menu_book:"):
            render_answer(turn["result"], i)


def render(api: ApiClient, modes: list[dict[str, str]]) -> None:
    names = [m["name"] for m in modes]
    descriptions = {m["name"]: m["description"] for m in modes}
    left, right, clear = st.columns([3, 1.4, 0.8], vertical_alignment="bottom")
    with left:
        mode = st.segmented_control(
            "Режим поиска", names, default=names[-1], key="chat_mode", required=True
        )
    with right:
        k = st.slider("Фрагментов в контексте (k)", 1, 20, 8, key="chat_k")
    with clear:
        if st.button("Очистить диалог", width="stretch"):
            st.session_state["conversation"] = []
    mode = mode or names[-1]
    st.caption(descriptions[mode])

    turns: list[dict[str, Any]] = st.session_state.setdefault("conversation", [])
    render_conversation(turns)

    question = st.chat_input("Ваш вопрос по документам", key="chat_question")
    if question:
        with st.spinner("Ищу фрагменты и готовлю ответ…"):
            result = session.call(api.forward, question, mode, k)
        if result is not None:
            turns.append({"question": question, "result": result})
            st.rerun()
