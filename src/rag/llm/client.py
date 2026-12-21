"""Клиент LLM (OpenAI-совместимый API) с повторами и ограничением частоты."""

import logging
import math
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import openai
from tenacity import RetryCallState, Retrying, retry_if_exception, wait_exponential

from rag.config import LLMSettings
from rag.errors import DependencyUnavailable

logger = logging.getLogger(__name__)

_MAX_ATTEMPTS = 5  # сетевые ошибки и 5xx; 429 повторяется до retry_deadline_s
_MAX_RETRY_AFTER_S = 120.0  # слишком большой Retry-After не должен подвесить вызов
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_RETRYABLE = (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError)

WaitStrategy = Callable[[RetryCallState], float]
_DEFAULT_WAIT = wait_exponential(multiplier=1, max=30)


class RateLimitTimeout(TimeoutError):
    """Место в окне частоты не освободится за отведённое время."""


class RateLimiter:
    """Не больше `per_minute` занятий за любые скользящие 60 секунд (потокобезопасно)."""

    WINDOW_S = 60.0

    def __init__(self, per_minute: int) -> None:
        self._limit = per_minute
        self._taken: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self, timeout: float | None = None) -> None:
        """Ждёт места в окне и занимает его; если за `timeout` секунд места не будет —
        `RateLimitTimeout` сразу, без ожидания."""
        end = math.inf if timeout is None else time.monotonic() + timeout
        if not self._lock.acquire(timeout=-1 if timeout is None else timeout):
            raise RateLimitTimeout("очередь лимитера не освободилась вовремя")
        try:
            while True:
                now = time.monotonic()
                while self._taken and now - self._taken[0] >= self.WINDOW_S:
                    self._taken.popleft()
                if len(self._taken) < self._limit:
                    self._taken.append(now)
                    return
                pause = self._taken[0] + self.WINDOW_S - now
                if now + pause > end:
                    raise RateLimitTimeout("лимит запросов в минуту не даст отправить запрос")
                time.sleep(pause)
        finally:
            self._lock.release()


@dataclass(frozen=True)
class ChatResult:
    text: str
    tokens_in: int
    tokens_out: int


def _error(state: RetryCallState) -> BaseException | None:
    return state.outcome.exception() if state.outcome else None


def _retry_after(exc: BaseException | None) -> float:
    """Секунды из заголовка `Retry-After` (только число); нет заголовка — 0."""
    headers = getattr(getattr(exc, "response", None), "headers", {})
    try:
        return min(float(headers.get("retry-after", 0)), _MAX_RETRY_AFTER_S)
    except ValueError:
        return 0.0


def _patient(exc: BaseException | None) -> bool:
    """429 из-за частоты: повторяется до `retry_deadline_s`; исчерпанная квота — нет."""
    return isinstance(exc, openai.RateLimitError) and "insufficient_quota" not in (
        exc.code,
        exc.type,
    )


class LLM:
    """Синхронный клиент `/chat/completions`.

    Повторяются сетевые ошибки, таймауты, 429 и 5xx: пауза экспоненциальная, но не короче
    `Retry-After`. 429 повторяется до `retry_deadline_s`, остальное — не больше 5 попыток.
    """

    def __init__(
        self,
        settings: LLMSettings,
        client: openai.OpenAI | None = None,
        retry_wait: WaitStrategy = _DEFAULT_WAIT,
    ) -> None:
        self._s = settings
        if client is None:
            key = os.environ.get(settings.api_key_env)
            if not key:
                raise ValueError(
                    f"не задан ключ LLM: переменная окружения {settings.api_key_env} пуста "
                    "(укажите её в .env или в окружении)"
                )
            client = openai.OpenAI(
                base_url=settings.base_url,
                api_key=key,
                timeout=settings.timeout_s,
                max_retries=0,  # повторами управляет tenacity
            )
        self._client = client
        self._wait = retry_wait
        self._limiter = RateLimiter(settings.requests_per_minute)

    def chat(self, messages: list[dict[str, str]], temperature: float | None = None) -> ChatResult:
        """Ответ модели без блоков `<think>` и расход токенов.

        `retry_deadline_s` — предел на весь вызов, включая ожидание лимитера и паузы."""
        end = time.monotonic() + self._s.retry_deadline_s

        def remaining() -> float:
            return max(end - time.monotonic(), 0.0)

        def wait(state: RetryCallState) -> float:
            return min(max(self._wait(state), _retry_after(_error(state))), remaining())

        def stop(state: RetryCallState) -> bool:
            exhausted = state.attempt_number >= _MAX_ATTEMPTS and not _patient(_error(state))
            return exhausted or not remaining()

        try:
            for attempt in Retrying(
                retry=retry_if_exception(lambda e: isinstance(e, _RETRYABLE)),
                stop=stop,
                wait=wait,
                reraise=True,
            ):
                with attempt:
                    self._limiter.acquire(timeout=remaining())
                    response = self._client.chat.completions.create(
                        model=self._s.model,
                        messages=messages,  # type: ignore[arg-type]
                        temperature=self._s.temperature if temperature is None else temperature,
                    )
        except (openai.OpenAIError, RateLimitTimeout) as exc:
            raise DependencyUnavailable("llm", f"llm: {exc}") from exc
        usage = response.usage
        return ChatResult(
            text=_THINK.sub("", response.choices[0].message.content or "").strip(),
            tokens_in=usage.prompt_tokens if usage else 0,
            tokens_out=usage.completion_tokens if usage else 0,
        )

    def ping(self, timeout: float = 2.0) -> bool:
        """Доступен ли API (`GET /models`, токены не расходуются, без повторов и лимитера)."""
        try:
            self._client.models.list(timeout=timeout)
        except Exception as exc:
            logger.warning("ping llm %s/models: %s", self._s.base_url, type(exc).__name__)
            return False
        return True
