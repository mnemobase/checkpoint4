"""Вкладка «Метрики»: сравнение режимов по метрике экспериментов и список экспериментов."""

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from ui import session, theme
from ui.api_client import ApiClient

DEFAULT_METRIC = "mrr@10"
REPEAT_STD_SUFFIX = "_repeat_std"
EMPTY_TEXT = "Эксперименты ещё не запускались — см. README"

STATUS_LABELS = {
    "pending": "в очереди",
    "running": "идёт",
    "done": "готов",
    "failed": "ошибка",
}


def group_label(group: str) -> str:
    kind, _, name = group.partition(":")
    if kind == "paper":
        return f"статья: {name}"
    if kind == "modality":
        return f"модальность: {name}"
    return "все вопросы" if group == "all" else group


def runs_of_kind(done: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    """Завершённые эксперименты одного типа: `retrieval` или `ragas`."""
    return [e for e in done if e["params"].get("kind", "retrieval") == kind]


def metric_options(api: ApiClient, runs: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Метрики (`mrr@10` первой) и группы экспериментов `runs`, кроме разброса между повторами."""
    metrics: set[str] = set()
    groups: set[str] = set()
    for e in runs:
        for r in session.call(api.experiment_metrics, e["id"]) or []:
            if not r["metric"].endswith(REPEAT_STD_SUFFIX):
                metrics.add(r["metric"])
                groups.add(r["group"])
    return (
        sorted(metrics, key=lambda m: (m != DEFAULT_METRIC, m)),
        sorted(groups, key=lambda g: (g != "all", not g.startswith("modality:"), g)),
    )


def compare_chart(rows: list[dict[str, Any]], metric: str) -> alt.LayerChart:
    """Горизонтальные столбцы по экспериментам (порядок API: от лучшего) и усы ± std."""
    frame = pd.DataFrame(rows)
    frame["std"] = frame["std"].astype(float)
    frame["lo"] = frame["value"] - frame["std"].fillna(0)
    frame["hi"] = frame["value"] + frame["std"].fillna(0)
    order = list(frame["experiment"])
    y = alt.Y("experiment:N", sort=order, title=None, axis=alt.Axis(labelLimit=320))
    color = alt.Color(
        "mode:N",
        title="Режим",
        scale=alt.Scale(domain=list(theme.MODE_COLORS), range=list(theme.MODE_COLORS.values())),
        legend=alt.Legend(orient="top"),
    )
    tooltip = [
        alt.Tooltip("experiment:N", title="Эксперимент"),
        alt.Tooltip("mode:N", title="Режим"),
        alt.Tooltip("value:Q", title=metric, format=".4f"),
        alt.Tooltip("std:Q", title="std", format=".4f"),
    ]
    base = alt.Chart(frame).encode(y=y)
    bars = base.mark_bar(height={"band": 0.62}, cornerRadiusEnd=2).encode(
        x=alt.X("value:Q", title=metric), color=color, tooltip=tooltip
    )
    whiskers = (
        base.transform_filter("isValid(datum.std)")
        .mark_errorbar(ticks=True, color=theme.INK)
        .encode(x=alt.X("lo:Q", title=metric), x2="hi:Q")
    )
    return alt.LayerChart(layer=[bars, whiskers])


def experiments_frame(items: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for e in items:
        p = e["params"]
        rows.append(
            {
                "Эксперимент": e["name"],
                "Режим": p["mode"],
                "Тип": p["kind"],
                "k": p["k"],
                "Кандидатов": p["candidates"],
                "Аугментации": ", ".join(p["augment"]),
                "Доля корпуса": p["corpus_fraction"],
                "Статус": STATUS_LABELS.get(e["status"], e["status"]),
                "Датасет": e["dataset_version"],
                "Создан": pd.to_datetime(e["created_at"]),
                "Ошибка": e["error"] or "",
            }
        )
    return pd.DataFrame(rows)


def compare_section(api: ApiClient, metrics: list[str], groups: list[str], key: str) -> None:
    """Выбор метрики и группы и график сравнения экспериментов; `key` — префикс ключей виджетов."""
    left, right = st.columns(2)
    metric = left.selectbox("Метрика", metrics, key=f"{key}metric")
    group = right.selectbox("Группа вопросов", groups, format_func=group_label, key=f"{key}group")
    rows = session.call(api.compare, metric, group) if metric and group else None
    if rows:
        height = 40 * len(rows) + 110
        st.altair_chart(compare_chart(rows, metric), width="stretch", height=height)
        st.caption("Столбец — среднее по вопросам группы, усы — ± std (бутстрэп).")
    elif rows is not None:
        theme.show_empty("Для этой метрики и группы нет завершённых экспериментов.")


def render(api: ApiClient) -> None:
    page = session.call(api.experiments, limit=100)
    if page is None:
        return
    items: list[dict[str, Any]] = page["items"]
    if not items:
        st.info(EMPTY_TEXT)
        return
    done = [e for e in items if e["status"] == "done"]
    metrics, groups = metric_options(api, runs_of_kind(done, "retrieval"))
    compare_section(api, metrics or [DEFAULT_METRIC], groups or ["all"], key="")
    ragas_metrics, ragas_groups = metric_options(api, runs_of_kind(done, "ragas"))
    if ragas_metrics:
        st.subheader("Оценка ответов (Ragas)")
        compare_section(api, ragas_metrics, ragas_groups, key="ragas_")

    st.subheader("Эксперименты")
    st.dataframe(
        experiments_frame(items),
        hide_index=True,
        width="stretch",
        column_config={"Создан": st.column_config.DatetimeColumn(format="DD.MM.YYYY HH:mm")},
    )
