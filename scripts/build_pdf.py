"""Сборка PDF «Практическая ценность» из Markdown (ЧП2): одна страница A4, кириллица.

Запуск из корня репозитория: `uv run python scripts/build_pdf.py [вход.md] [выход.pdf]`
(по умолчанию docs/practical_value.md -> docs/practical_value.pdf).
Поддерживается простой Markdown: `#`/`##` заголовки, абзацы, списки `- `, `**жирный**`,
`_курсив_`, `` `код` ``. Шрифт DejaVuSans берётся из пакета matplotlib. Если страниц
больше одной, скрипт завершается с ошибкой.
"""

import re
import sys
from html import escape
from pathlib import Path

import matplotlib
import pypdfium2
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Flowable, ListFlowable, ListItem, Paragraph, SimpleDocTemplate

FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for name, file in {
    "DejaVu": "DejaVuSans.ttf",
    "DejaVu-Bold": "DejaVuSans-Bold.ttf",
    "DejaVu-Oblique": "DejaVuSans-Oblique.ttf",
    "DejaVu-BoldOblique": "DejaVuSans-BoldOblique.ttf",
    "DejaVuMono": "DejaVuSansMono.ttf",
}.items():
    pdfmetrics.registerFont(TTFont(name, str(FONTS / file)))
pdfmetrics.registerFontFamily(
    "DejaVu",
    normal="DejaVu",
    bold="DejaVu-Bold",
    italic="DejaVu-Oblique",
    boldItalic="DejaVu-BoldOblique",
)

BODY = ParagraphStyle("body", fontName="DejaVu", fontSize=9.5, leading=12, spaceAfter=3)
TITLE = ParagraphStyle("title", parent=BODY, fontName="DejaVu-Bold", fontSize=14, leading=17)
HEADING = ParagraphStyle(
    "heading", parent=BODY, fontName="DejaVu-Bold", fontSize=11, leading=13.5, spaceBefore=4
)


def inline(text: str) -> str:
    """Markdown внутри строки -> разметка Paragraph reportlab."""
    text = escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", r'<font name="DejaVuMono">\1</font>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"<i>\1</i>", text)


def flowables(markdown: str) -> list[Flowable]:
    """Блоки Markdown (разделены пустыми строками) -> заголовки, абзацы и списки."""
    story: list[Flowable] = []
    for block in re.split(r"\n\s*\n", markdown.strip()):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if lines[0].startswith("# "):
            story.append(Paragraph(inline(lines[0][2:]), TITLE))
        elif lines[0].startswith("## "):
            story.append(Paragraph(inline(lines[0][3:]), HEADING))
        elif lines[0].startswith("- "):
            items: list[str] = []
            for line in lines:  # строка без «- » продолжает предыдущий пункт
                if line.startswith("- "):
                    items.append(line[2:])
                else:
                    items[-1] += " " + line
            story.append(
                ListFlowable(
                    [ListItem(Paragraph(inline(item), BODY)) for item in items],
                    bulletType="bullet",
                    bulletFontName="DejaVu",
                    bulletFontSize=9,
                    leftIndent=10,
                    spaceAfter=3,
                )
            )
        else:
            story.append(Paragraph(inline(" ".join(lines)), BODY))
    return story


def main() -> None:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/practical_value.md")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/practical_value.pdf")
    margin = 15 * mm
    doc = SimpleDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=margin,
        title="Практическая ценность RAG-сервиса",
    )
    doc.build(flowables(src.read_text(encoding="utf-8")))
    pdf = pypdfium2.PdfDocument(str(out))
    pages = len(pdf)
    pdf.close()
    print(f"{out}: страниц {pages}")
    if pages != 1:
        sys.exit(f"ошибка: PDF должен занимать 1 страницу, получилось {pages}")


if __name__ == "__main__":
    main()
