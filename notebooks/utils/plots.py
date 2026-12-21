"""Оформление графиков plotly для EDA.ipynb и ML.ipynb.

GitHub не исполняет JavaScript в ноутбуках, поэтому интерактивный вывод plotly там не виден.
По умолчанию графики выводятся рендерером `png` (статичная картинка через kaleido + Chrome):
она сохраняется в выводе ячейки и видна на GitHub. Для интерактивного просмотра локально:
`PLOTLY_RENDERER=notebook_connected uv run jupyter lab` (тогда на GitHub графики пропадут —
перед коммитом выполните ноутбук с рендерером по умолчанию).

`show(fig, "имя")` дополнительно сохраняет картинку в `notebooks/figures/имя.png` — её
подключает README.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

# порядок слотов фиксирован: соседние цвета различимы при дальтонизме
PALETTE = [
    "#257de0",  # синий
    "#f47230",  # оранжевый
    "#00b894",  # бирюзовый
    "#f2a600",  # жёлтый
    "#ee7fac",  # пурпурный
    "#008a17",  # зелёный
    "#6a4ce2",  # фиолетовый
    "#ec4647",  # красный
]
NEUTRAL = "#b5b5b5"  # «прочее», помехи, вторичная серия
MODALITY_COLORS = {
    "text": PALETTE[0],
    "table": PALETTE[1],
    "figure": PALETTE[2],
    "picture": PALETTE[2],
    "none": NEUTRAL,
}
MUTED = "#9dc8f7"  # светлая пара к PALETTE[0] (например, «без VLM» рядом с «с VLM»)
SEQUENTIAL = [
    [0.0, "#f4f8fd"],
    [0.15, "#cce3fd"],
    [0.35, "#84b9f3"],
    [0.55, "#338ced"],
    [0.75, "#2370cd"],
    [1.0, "#0e3d7e"],
]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FIGURES = Path(__file__).resolve().parents[1] / "figures"


def setup(width: int = 1000, height: int = 420, scale: float = 1.5) -> None:
    """Шаблон `rag` по умолчанию и рендерер: `png` (видно на GitHub) или `PLOTLY_RENDERER`."""
    axis = {
        "gridcolor": GRID,
        "linecolor": AXIS,
        "zeroline": False,
        "ticks": "",
        "title": {"font": {"color": INK_2}},
        "tickfont": {"color": INK_2},
        "automargin": True,
    }
    pio.templates["rag"] = go.layout.Template(
        layout={
            "font": {
                "family": "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif",
                "size": 13,
                "color": INK,
            },
            "title": {"font": {"size": 16}, "x": 0, "xanchor": "left", "xref": "paper"},
            "colorway": PALETTE,
            "paper_bgcolor": "white",
            "plot_bgcolor": "white",
            "xaxis": {**axis, "showline": True},
            "yaxis": {**axis, "showline": False},
            "legend": {"font": {"color": INK_2}, "title": {"font": {"color": INK_2}}},
            "bargap": 0.25,
            "bargroupgap": 0.08,
            "margin": {"l": 10, "r": 20, "t": 95, "b": 10},
            "width": width,
            "height": height,
            "hoverlabel": {"bgcolor": "white"},
        },
        data={
            "bar": [go.Bar(marker={"line": {"color": "white", "width": 1}})],
            "scatter": [go.Scatter(line={"width": 2}, marker={"size": 9})],
        },
    )
    pio.templates.default = "plotly_white+rag"
    renderer = os.environ.get("PLOTLY_RENDERER", "png")
    pio.renderers.default = renderer
    if renderer == "png":
        pio.renderers["png"].scale = scale


def show(fig: go.Figure, name: str | None = None) -> None:
    """Показать график; с `name` — ещё и сохранить `notebooks/figures/<name>.png` для README."""
    if name:
        FIGURES.mkdir(exist_ok=True)
        fig.write_image(FIGURES / f"{name}.png", scale=2)
    fig.show()


def short(name: object) -> str:
    """Короткая подпись документа: имя файла без `.pdf`."""
    return str(name).removesuffix(".pdf")


def heatmap(
    table: pd.DataFrame,
    title: str,
    fmt: str = ".2f",
    zmax: float | None = None,
    colorbar: bool = False,
) -> go.Heatmap:
    """Тепловая карта таблицы (одна гамма синего) с подписанными значениями ячеек; строки
    сверху вниз в порядке таблицы. Возвращает трассу — её кладут в фигуру или подграфик."""
    z = table.to_numpy(dtype=float)
    return go.Heatmap(
        z=z,
        x=[short(c) for c in table.columns],
        y=[short(i) for i in table.index],
        colorscale=SEQUENTIAL,
        zmin=0,
        zmax=zmax if zmax is not None else (float(np.nanmax(z)) if z.size else 1.0),
        texttemplate=f"%{{z:{fmt}}}",
        textfont={"size": 13},
        hovertemplate="%{y} × %{x}: %{z:" + fmt + "}<extra>" + title + "</extra>",
        showscale=colorbar,
        xgap=2,
        ygap=2,
    )


def heatmap_figure(table: pd.DataFrame, title: str, fmt: str = ".2f", **kwargs) -> go.Figure:
    """Отдельная фигура с одной тепловой картой."""
    fig = go.Figure(heatmap(table, title, fmt, **kwargs))
    fig.update_layout(title=title, height=110 + 42 * len(table), plot_bgcolor="white")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="bottom", showline=False)
    return fig


def errors(std: pd.Series | np.ndarray | list) -> dict:
    """Параметр `error_y`/`error_x` для усов ± std."""
    return {
        "type": "data",
        "array": list(np.asarray(std, dtype=float)),
        "thickness": 1.2,
        "width": 4,
        "color": INK_2,
    }
