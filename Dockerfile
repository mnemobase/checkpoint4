# Образ RAG-сервиса: один на api, worker и ui (CPU). Модели — отдельные контейнеры llama.cpp.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.15 /uv /usr/local/bin/uv

# opencv-python-headless (Docling) обходится без libGL, но нужен glib.
# Приложение работает от пользователя app с uid 10001. Каталог кэша моделей создаётся
# заранее с владельцем app: пустой именованный том при первом монтировании наследует его.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home app \
    && mkdir -p /app /home/app/.cache/huggingface /home/app/.cache/fastembed \
    && chown -R app:app /app /home/app

USER app
WORKDIR /app
# UV_LINK_MODE=copy — кэш uv смонтирован отдельно, жёсткие ссылки не работают;
# UV_PYTHON_DOWNLOADS=never — Python образа, свой не качать; PATH — команды из .venv;
# HF_HOME и FASTEMBED_CACHE_PATH — кэши моделей Docling и BM25 в томе /home/app/.cache.
ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/app/.cache/huggingface \
    FASTEMBED_CACHE_PATH=/home/app/.cache/fastembed

# Зависимости отдельным слоем: правка кода его не пересобирает.
COPY --chown=app:app pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/home/app/.cache/uv,uid=10001,gid=10001 \
    uv sync --locked --no-dev --no-install-project --compile-bytecode
COPY --chown=app:app . .
RUN --mount=type=cache,target=/home/app/.cache/uv,uid=10001,gid=10001 \
    uv sync --locked --no-dev

CMD ["python", "-m", "app.cli", "--help"]
