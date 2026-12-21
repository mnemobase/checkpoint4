"""Вкладка «Документы»: загрузка в общий корпус, статусы индексации, удаление (админ)."""

from typing import Any

import pandas as pd
import streamlit as st

from ui import session, theme
from ui.api_client import ApiClient, ApiError

# Совпадает с `parsing.extensions` в config.yaml; остальное API отклонит с 400.
EXTENSIONS = ["pdf", "docx", "pptx", "html", "md", "txt"]
REFRESH_SECONDS = 3

STATUS_LABELS = {
    "pending": "в очереди",
    "processing": "индексируется",
    "ready": "готов",
    "failed": "ошибка",
}
_STATUS_COLORS = {"в очереди": "#8A6D1F", "индексируется": "#2F6DB5", "готов": "#2A7A4B"}
_BUSY = {"pending", "processing"}


def documents_frame(items: list[dict[str, Any]]) -> pd.DataFrame:
    rows = [
        {
            "№": d["id"],
            "Файл": d["filename"],
            "Статус": STATUS_LABELS.get(d["status"], d["status"]),
            "Страниц": d["n_pages"],
            "Фрагментов": d["n_chunks"],
            "Разбор, с": d["parse_seconds"],
            "Загружен": pd.to_datetime(d["created_at"]),
            "Ошибка": d["error"] or "",
        }
        for d in items
    ]
    return pd.DataFrame(rows)


def render_upload(api: ApiClient) -> None:
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader(
            "Документы в общий корпус",
            type=EXTENSIONS,
            accept_multiple_files=True,
            help="После загрузки файл ставится в очередь; индексацию выполняет worker.",
        )
        submitted = st.form_submit_button("Загрузить", type="primary")
    if not submitted or not files:
        return
    for file in files:
        try:
            doc = api.upload(file.name, file.getvalue())
        except ApiError as err:
            if err.status == 409:
                st.warning(f"{file.name}: {err.detail}")
            else:
                session.show_error(err)
            continue
        st.success(f"{file.name}: принят, документ #{doc['id']} в очереди на индексацию.")
        st.session_state["docs_busy"] = True


def render_delete(api: ApiClient, items: list[dict[str, Any]]) -> None:
    """Удаление документа — только для администратора (права проверяет и API)."""
    with st.expander("Удалить документ"):
        doc = st.selectbox(
            "Документ",
            items,
            format_func=lambda d: f"#{d['id']} {d['filename']}",
            key="delete_doc",
        )
        sure = st.checkbox("Удалить файл и его фрагменты из индекса без возможности отмены")
        if st.button("Удалить документ", disabled=not sure) and doc is not None:
            try:
                api.delete_document(doc["id"])
            except ApiError as err:
                session.show_error(err)
                return
            st.toast(f"Документ #{doc['id']} удалён")
            st.rerun()


def _documents_table(api: ApiClient) -> None:
    page = session.call(api.documents, limit=100)
    if page is None:
        return
    items: list[dict[str, Any]] = page["items"]
    busy = any(d["status"] in _BUSY for d in items)
    if busy != st.session_state.get("docs_busy", False):
        st.session_state["docs_busy"] = busy
        st.rerun()
    if not items:
        theme.show_empty(
            "Документов пока нет. Загрузите PDF, DOCX или Markdown, "
            "и после индексации по ним можно задавать вопросы."
        )
        return
    caption = f"Всего документов: {page['total']}"
    if page["total"] > len(items):
        caption += f", показаны последние {len(items)}"
    if busy:
        caption += f". Идёт индексация, таблица обновляется каждые {REFRESH_SECONDS} с"
    st.caption(caption)
    frame = documents_frame(items)
    st.dataframe(
        frame.style.map(
            lambda label: f"color: {_STATUS_COLORS.get(label, '#B42318')}; font-weight: 600",
            subset=["Статус"],
        ).format({"Страниц": "{:.0f}", "Фрагментов": "{:.0f}", "Разбор, с": "{:.1f}"}, na_rep=""),
        hide_index=True,
        width="stretch",
        column_config={
            "Загружен": st.column_config.DatetimeColumn(format="DD.MM.YYYY HH:mm"),
        },
    )
    if session.is_admin():
        render_delete(api, items)


def render(api: ApiClient) -> None:
    render_upload(api)
    run_every = REFRESH_SECONDS if st.session_state.get("docs_busy") else None
    st.fragment(run_every=run_every)(_documents_table)(api)
