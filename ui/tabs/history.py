"""Вкладка «История»: статистика задержек, фильтры, постраничная таблица, очистка."""

from typing import Any

import pandas as pd
import streamlit as st

from ui import session, theme
from ui.api_client import ApiClient

PAGE_SIZE = 20
ALL_MODES = "все режимы"


def render_stats(api: ApiClient) -> None:
    stats = session.call(api.stats)
    if stats is None:
        return
    latency = stats["latency_ms"]
    cards = st.columns(5)
    cards[0].metric("Запросов", stats["total"], border=True)
    cards[1].metric("Отказов", stats["refused"], border=True)
    for card, q in zip(cards[2:], ("p50", "p90", "p99"), strict=True):
        card.metric(f"Задержка {q}", theme.fmt_ms(latency[q]), border=True)
    if stats["by_mode"]:
        theme.show_meta([theme.mode_chip(mode, n) for mode, n in stats["by_mode"].items()])


def history_frame(items: list[dict[str, Any]]) -> pd.DataFrame:
    rows = [
        {
            "Время": pd.to_datetime(h["created_at"]),
            "Режим": h["mode"],
            "Вопрос": h["question"],
            "Ответ": theme.snippet(h["answer"], 160),
            "Отказ": h["refused"],
            "Задержка, мс": round(h["latency_ms"]),
            "Токены": f"{h['tokens_in']} / {h['tokens_out']}",
            "Источников": len(h["sources"]),
        }
        for h in items
    ]
    return pd.DataFrame(rows)


def _reset_page() -> None:
    st.session_state["history_page"] = 0


def render_filters(names: list[str]) -> dict[str, str | None]:
    cols = st.columns([1.2, 1.6, 2.2])
    mode = cols[0].selectbox(
        "Режим", [ALL_MODES, *names], key="history_mode", on_change=_reset_page
    )
    period = cols[1].date_input(
        "Период", value=[], format="DD.MM.YYYY", key="history_period", on_change=_reset_page
    )
    text = cols[2].text_input(
        "Текст вопроса", placeholder="подстрока", key="history_q", on_change=_reset_page
    )
    dates = [d.isoformat() for d in (period if isinstance(period, tuple) else (period,)) if d]
    return {
        "mode": None if mode == ALL_MODES else mode,
        "date_from": dates[0] if dates else None,
        "date_to": dates[-1] if dates else None,
        "q": text.strip() or None,
    }


def render_pager(total: int) -> None:
    page = st.session_state.get("history_page", 0)
    first = page * PAGE_SIZE + 1 if total else 0
    last = min(total, (page + 1) * PAGE_SIZE)
    prev, info, nxt = st.columns([1, 3, 1], vertical_alignment="center")
    if prev.button("Назад", disabled=page == 0, width="stretch"):
        st.session_state["history_page"] = page - 1
        st.rerun()
    info.caption(f"{first}–{last} из {total}")
    if nxt.button("Вперёд", disabled=last >= total, width="stretch"):
        st.session_state["history_page"] = page + 1
        st.rerun()


def render_clear(api: ApiClient) -> None:
    with st.expander("Очистить историю"):
        everything = session.is_admin() and st.checkbox("Включая запросы других пользователей")
        st.caption("Записи удаляются без возможности восстановления.")
        if st.button("Да, очистить историю", type="primary"):
            result = session.call(api.clear_history, everything=everything)
            if result is not None:
                _reset_page()
                st.toast(f"Удалено записей: {result['deleted']}")
                st.rerun()


def render(api: ApiClient, modes: list[dict[str, str]]) -> None:
    render_stats(api)
    st.divider()
    filters = render_filters([m["name"] for m in modes])
    offset = st.session_state.get("history_page", 0) * PAGE_SIZE
    page = session.call(api.history, **filters, limit=PAGE_SIZE, offset=offset)
    if page is None:
        return
    if not page["items"]:
        theme.show_empty("Запросов не найдено. История пополняется вопросами из вкладки «Чат».")
    else:
        st.dataframe(
            history_frame(page["items"]),
            hide_index=True,
            width="stretch",
            column_config={
                "Время": st.column_config.DatetimeColumn(format="DD.MM.YYYY HH:mm:ss"),
                "Отказ": st.column_config.CheckboxColumn(),
            },
        )
        render_pager(page["total"])
    render_clear(api)
