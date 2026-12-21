"""Оформление: палитра режимов поиска, стили страницы и небольшие HTML-фрагменты."""

from html import escape

import streamlit as st

MODE_COLORS: dict[str, str] = {
    "bm25": "#B7791F",
    "dense": "#2F6DB5",
    "hybrid": "#2A8C76",
    "hybrid_rerank": "#8A3D8F",
}

INK = "#1D2733"
MUTED = "#5F6B7A"
LINE = "#E3E6EA"
SURFACE = "#F5F6F8"

_READING_FONT = '"Charter", "Iowan Old Style", "Palatino Linotype", "Georgia", serif'


def _mode_rules() -> str:
    """Цветная линия сверху у колонок сравнения и слева у ответов — по режиму."""
    return "\n".join(
        f".st-key-col-{mode} {{ border-top: 4px solid {color}; }}\n"
        f"div[class*='st-key-ans-{mode}-'] {{ border-left: 3px solid {color}; }}"
        for mode, color in MODE_COLORS.items()
    )


_CSS = f"""
<style>
.block-container {{ padding-top: 2.2rem; max-width: 1280px; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}
[data-testid="stTab"] p {{ font-size: 1.05rem; font-weight: 600; }}

.rg-head h1 {{ font-size: 1.9rem; font-weight: 700; margin: 0 0 .2rem 0; padding: 0; }}
.rg-head [data-testid="stHeaderActionElements"] {{ display: none; }}
.rg-head p {{ color: {MUTED}; max-width: 70ch; margin: 0 0 .6rem 0; }}

.rg-chip {{
  display: inline-flex; align-items: center; gap: .4rem;
  padding: .1rem .55rem; border-radius: 999px; font-size: .85rem; color: {INK};
  border: 1px solid var(--c); background: color-mix(in srgb, var(--c) 9%, white);
  white-space: nowrap;
}}
.rg-chip::before {{
  content: ""; width: .5rem; height: .5rem; border-radius: 50%; background: var(--c);
}}
.rg-chip b {{ font-weight: 600; font-variant-numeric: tabular-nums; }}

.rg-meta {{
  color: {MUTED}; font-size: .82rem; font-variant-numeric: tabular-nums;
  display: flex; flex-wrap: wrap; gap: .3rem 1rem; align-items: center; margin-top: .35rem;
}}

div[class*='st-key-ans-'] {{ padding-left: .9rem; }}
div[class*='st-key-ans-'] p, div[class*='st-key-ans-'] li {{
  font-family: {_READING_FONT}; font-size: 1.06rem; line-height: 1.6; color: {INK};
  max-width: 75ch;
}}

.rg-refused {{
  border: 1px dashed #B8C0CA; border-radius: 6px; padding: .6rem .9rem;
  color: {MUTED}; font-style: italic; background: {SURFACE}; max-width: 75ch;
}}

div[class*='st-key-col-'] {{
  background: {SURFACE}; border-radius: 0 0 8px 8px; padding: .8rem .9rem 1rem;
}}
.rg-col-desc {{ color: {MUTED}; font-size: .85rem; min-height: 2.6em; margin: .2rem 0 .5rem; }}
.rg-hit {{ border-top: 1px solid {LINE}; padding: .5rem 0; font-size: .88rem; color: {INK}; }}
.rg-hit .rg-hit-src {{ font-weight: 600; }}
.rg-hit .rg-hit-score {{ color: {MUTED}; float: right; font-variant-numeric: tabular-nums; }}
.rg-hit .rg-hit-text {{ color: {MUTED}; margin-top: .2rem; }}
.rg-latency {{ font-size: 1.5rem; font-weight: 700; color: {INK}; font-variant-numeric: tabular-nums; }}

.rg-empty {{ color: {MUTED}; padding: 1.2rem 0; }}
{_mode_rules()}
</style>
"""


def html(markup: str) -> None:
    """Выводит готовый HTML-фрагмент (стили — из `inject_css`)."""
    st.markdown(markup, unsafe_allow_html=True)


def inject_css() -> None:
    html(_CSS)


def mode_chip(mode: str, count: int | None = None) -> str:
    """HTML-чип режима: цветная точка, имя и (необязательно) число."""
    tail = f" <b>{count}</b>" if count is not None else ""
    color = MODE_COLORS.get(mode, MUTED)
    return f'<span class="rg-chip" style="--c:{color}">{escape(mode)}{tail}</span>'


def show_empty(text: str) -> None:
    """Приглушённая подсказка вместо пустого содержимого вкладки."""
    html(f'<div class="rg-empty">{text}</div>')


def show_meta(parts: list[str]) -> None:
    """Строка мелких пометок (чипы, задержка, токены) из готовых HTML-фрагментов."""
    html(f'<div class="rg-meta">{"".join(parts)}</div>')


def fmt_ms(ms: float) -> str:
    """Задержка по-русски: `350 мс` или `2,4 с`."""
    if ms < 1000:
        return f"{ms:.0f} мс"
    return f"{ms / 1000:.1f} с".replace(".", ",")


def fmt_pages(start: int | None, end: int | None) -> str:
    if start is None:
        return "страница не указана"
    if end is None or end == start:
        return f"с. {start}"
    return f"с. {start}–{end}"


def snippet(text: str, limit: int) -> str:
    """Начало текста не длиннее `limit` символов, по границе слова."""
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[:limit].rsplit(" ", 1)[0] + "…"
