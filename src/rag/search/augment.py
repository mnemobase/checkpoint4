"""Аугментации поискового запроса: перевод, перефраз, опечатки и HyDE.

Ответы LLM кэшируются в `<runs>/_cache/augment.jsonl` по ключу `(вид, вопрос)`: повторные
прогоны экспериментов не тратят запросы.
"""

import json
import logging
import random
import re
import threading
from collections.abc import Callable
from functools import cache
from pathlib import Path

from rag.components import Components
from rag.llm.client import LLM

logger = logging.getLogger(__name__)

CACHE_FILE = Path("_cache") / "augment.jsonl"  # относительно каталога прогонов
AUGMENTATIONS = ("en", "paraphrase", "typos", "hyde")
_TYPO_SHARE = 0.1
_TYPO_WORD = re.compile(r"[^\W\d_]{4,}")  # только буквы: числа и идентификаторы не трогаются
_CACHE_LOCK = threading.Lock()

PROMPTS = {
    "en": (
        "Переведи вопрос пользователя на английский язык. Термины, обозначения, формулы и "
        "числа сохрани без изменений. Выведи только перевод, без пояснений."
    ),
    "paraphrase": (
        "Перефразируй вопрос пользователя другими словами на том же языке, на котором он "
        "задан. Смысл, термины, обозначения и числа сохрани. Выведи только новый вопрос."
    ),
    "hyde": (
        "Напиши на английском языке короткий абзац (3–5 предложений) в стиле научной статьи, "
        "который мог бы отвечать на вопрос пользователя. Выведи только абзац."
    ),
}


@cache
def _load_cache(path: Path) -> dict[tuple[str, str], str]:
    """Кэш ответов LLM; файл читается один раз за процесс."""
    items: dict[tuple[str, str], str] = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for n, line in enumerate(f, start=1):
                try:
                    item = json.loads(line)
                    items[(item["name"], item["question"])] = str(item["text"])
                except (ValueError, KeyError, TypeError):
                    logger.warning("%s:%d: битая строка кэша пропущена", path, n)
    return items


def rewrite(name: str, question: str, llm: LLM | None, cache_path: Path) -> str:
    """Ответ LLM с промптом `PROMPTS[name]` на вопрос (temperature=0, через кэш)."""
    with _CACHE_LOCK:
        cached = _load_cache(cache_path.resolve())
    if (name, question) in cached:
        return cached[(name, question)]
    if llm is None:
        raise ValueError(
            f"аугментация {name!r} использует LLM, но клиент LLM не создан: не задан ключ API "
            "(переменная окружения из llm.api_key_env, по умолчанию LLM_API_KEY)"
        )
    messages = [
        {"role": "system", "content": PROMPTS[name]},
        {"role": "user", "content": question},
    ]
    text = llm.chat(messages, temperature=0.0).text.strip()
    if not text:  # пустой ответ не кэшируется: запрос остаётся исходным
        return question
    line = json.dumps({"name": name, "question": question, "text": text}, ensure_ascii=False)
    with _CACHE_LOCK:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        cached[(name, question)] = text
    return text


def _typo(word: str, rng: random.Random) -> str:
    """Перестановка соседних букв или пропуск буквы; первая буква не трогается."""
    i = rng.randrange(1, len(word) - 1)
    if rng.random() < 0.5 and word[i] != word[i + 1]:
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    return word[:i] + word[i + 1 :]


def typos(question: str, seed: int) -> str:
    """Детерминированные опечатки: 10% буквенных слов длиной ≥ 4, не меньше одного."""
    words = list(_TYPO_WORD.finditer(question))
    if not words:
        return question
    rng = random.Random(seed)
    picked = rng.sample(words, max(1, round(len(words) * _TYPO_SHARE)))
    # с конца, чтобы замены не сбивали позиции следующих совпадений
    for match in sorted(picked, key=lambda m: m.start(), reverse=True):
        question = question[: match.start()] + _typo(match.group(), rng) + question[match.end() :]
    return question


def components_augmenter(components: Components, seed: int) -> Callable[[str, str], list[str]]:
    """`augmenter(вопрос, вид)` для `run_retrieval_eval`: один дополнительный запрос.

    Без ключа LLM работает только `typos`, остальные виды — `ValueError`."""
    try:
        llm: LLM | None = components.llm
    except ValueError:
        llm = None
    cache_path = components.settings.paths.runs / CACHE_FILE

    def augmenter(question: str, kind: str) -> list[str]:
        if kind == "typos":
            return [typos(question, seed)]
        return [rewrite(kind, question, llm, cache_path)]

    return augmenter
