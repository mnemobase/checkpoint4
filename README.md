# LLM Wiki — ответы по документам

Сервис проекта LLM Wiki для поиска информации в документах и ответов на вопросы с цитированием
источников. Пользователь загружает материалы через Streamlit, дожидается индексации и задаёт
вопросы по сформированному корпусу. Backend реализован на FastAPI.

Поиск и генерация ответа: **BM25 + dense (RRF) → reranker → LLM**.

Docling извлекает структуру и текст PDF, DOCX, PPTX, HTML, MD и TXT. OCR включён;
рисунки описывает Xiaomi-OCR, затем описания индексируются как текст.
Локальные модели работают через llama.cpp на CPU: Qwen3-Embedding-0.6B,
Qwen3-Reranker-0.6B и Xiaomi-OCR-0. Генерация ответа — внешний OpenAI-совместимый API.
Имена моделей и адреса задаются в `config.yaml`, секреты — через окружение.
Для vision используется llama.cpp `server-v1.2.0`, поддерживающий формат GGUF Xiaomi-OCR.

## Как работает сервис

```text
Загрузка → API → файл на диске + очередь PostgreSQL
                      ↓
                   worker → Docling + OCR + описание картинок
                      ↓
                   chunking → dense/BM25-векторы → Qdrant

Вопрос → API → гибридный поиск в Qdrant → reranker → LLM
                                                    ↓
                                      ответ с источниками + история PostgreSQL
```

PostgreSQL хранит пользователей, очередь и историю. Qdrant хранит поисковый индекс:
тексты чанков, метаданные источников и векторы. Содержимое исходных файлов хранится на диске.

## Запуск

Нужны Docker Compose, около 12 ГБ RAM и ключ внешнего LLM.
При первом запуске контейнеры `embed`, `rerank` и `vision` скачивают свои модели.
При первой обработке PDF worker дополнительно скачивает модели Docling и токенизатор.
Файлы сохраняются в Docker volumes для следующих запусков.

```bash
cp .env.example .env
# Заполните LLM_API_KEY, JWT_SECRET (не менее 32 символов), POSTGRES_PASSWORD,
# QDRANT_API_KEY, ADMIN_USERNAME и ADMIN_PASSWORD (не менее 8 символов).

make up
```

`make up` подготавливает права каталогов для контейнерного пользователя и запускает стек.
`make down` останавливает его с сохранением данных; `make logs` показывает логи.

- Streamlit: <http://localhost:8501> — вход, регистрация и две страницы: «Документы» и «Вопросы».
- Swagger UI: <http://localhost:8080/docs> — кнопка Authorize принимает логин/пароль.
- Готовность зависимостей: <http://localhost:8080/health>.

Документ сначала получает статус `pending`; worker последовательно обрабатывает файлы,
затем выставляет `ready` либо `failed`. Интерфейс проверяет статусы каждые 3 секунды.
После готовности задайте вопрос на второй странице. Ответ возвращается целиком в одном
HTTP-запросе, вместе с фрагментами, именами файлов и страницами. Каждый вопрос независим.
Поиск идёт по общему корпусу всех пользователей. История и статистика доступны только
для собственных запросов пользователя. Регистрация доступна в боковой панели Streamlit
и через `POST /auth/register`. После регистрации интерфейс автоматически выполняет вход.
Администратор создаётся из `.env` при старте.

Начальный корпус можно загрузить командой:

```bash
make seed
```

## Пример API

```bash
# Подставьте свои ADMIN_USERNAME и ADMIN_PASSWORD.
# Полученный access_token используйте в TOKEN ниже.
curl -sS http://localhost:8080/auth/token \
  --data-urlencode 'username=admin' --data-urlencode 'password=your-password'

TOKEN='access_token из ответа'
curl -sS http://localhost:8080/documents \
  -H "Authorization: Bearer $TOKEN" -F 'file=@data/documents/Attention is all you need.pdf'

# Подставьте id документа; дождитесь status=ready.
curl -sS http://localhost:8080/documents/1 -H "Authorization: Bearer $TOKEN"

curl -sS http://localhost:8080/forward \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"question":"Как устроен scaled dot-product attention?"}'
```

`POST /forward` принимает `question` и необязательный `k` (1–20; по умолчанию из конфига).
Ответ содержит `answer`, `sources`, `latency_ms`, `tokens_in`, `tokens_out`, `refused` и id истории.
Если индекс пуст, возвращается «В документах нет ответа на этот вопрос.» без вызова LLM.
Пока новый документ обрабатывается, поиск использует уже готовый индекс.

| Маршрут | Назначение | Доступ |
|---|---|---|
| `GET /info`, `GET /health` | Модели и готовность | Публичный |
| `POST /auth/register`, `POST /auth/token` | Регистрация и JWT | Публичный |
| `POST /documents`, `GET /documents`, `GET /documents/{id}` | Загрузка и статусы | JWT |
| `DELETE /documents/{id}` | Удаление файла и его чанков | JWT администратора |
| `POST /forward` | Поиск и ответ LLM | JWT |
| `GET /history`, `DELETE /history` | Своя история; пагинация limit/offset | JWT |
| `GET /stats` | Число успешных вызовов /forward, отказы, p50/p90/p99 времени ответа | JWT |

Ошибки: `400` — неверный файл, `401` — неверный JWT/логин, `403` — нет прав,
`404` — документ отсутствует, `409` — дубликат или документ обрабатывается,
`413` — превышен размер, `422` — неверные поля, `503` — недоступна зависимость.

## Данные и конфигурация

- PostgreSQL (`pgdata`): пользователи, очередь документов, история ответов.
- Qdrant (`qdrant`): коллекция `chunks_512`, тексты/метаданные чанков и dense/BM25-векторы.
- `data/uploads`: принятые файлы; `data/parsed`: кэш разбора Docling.
- Docker volume `models`: GGUF; `cache`: скачанные модели Docling, BM25 и токенизатор.

API и worker видят общий `./data`. Вопросы обрабатывает API, документы — один worker;
несколько worker не поддерживаются. Векторы документов считаются при индексации,
вектор вопроса — при каждом вопросе. Ответы LLM и результаты поиска не кэшируются.
Ключ файлового кэша учитывает содержимое, настройки разбора/vision и версию Docling.
Его можно удалить: следующий разбор будет выполнен заново. TTL и автоматической очистки нет.

Переопределения настроек: например `RAG_PARSING__OCR=false`, `RAG_RETRIEVAL__K=5`,
`RAG_VISION__ENABLED=false`. Для смены embedding-модели нужны подходящий токенизатор
(`src/rag/chunking.py`) и новая коллекция с переиндексацией. Автоматического пересчёта нет.
Внешний LLM использует таймаут `llm.timeout_s` и два стандартных повтора OpenAI SDK.
`/health` проверяет БД, Qdrant, embedding/reranker и включённый vision; доступность и квоту
внешнего LLM проверяет сам запрос `/forward`.

По умолчанию порты доступны только локально. `BIND_ADDR=0.0.0.0` публикует API и UI в сеть.

## Структура

```text
.
├── src/
│   ├── app/                         # Веб-сервис и фоновая обработка
│   │   ├── main.py                  # Создание FastAPI, запуск и обработка ошибок
│   │   ├── settings.py              # Настройки приложения, БД и JWT из окружения
│   │   ├── deps.py                  # Depends: сессия БД, RAG, пользователь и права
│   │   ├── auth.py                  # Хеширование паролей, создание и проверка JWT
│   │   ├── schemas.py               # Pydantic-схемы запросов и ответов API
│   │   ├── models.py                # ORM-модели пользователей, документов и истории
│   │   ├── database.py              # База ORM, движок и сессии SQLAlchemy
│   │   ├── services.py              # Загрузка, ответы, история и статистика
│   │   ├── worker.py                # Очередь PostgreSQL → индексация документов
│   │   ├── cli.py                   # Команда seed для загрузки начального корпуса
│   │   └── routes/                  # HTTP-маршруты
│   │       ├── auth.py              # Регистрация и выдача токенов
│   │       ├── documents.py         # Загрузка, список, статусы и удаление файлов
│   │       ├── queries.py           # Вопросы, история и статистика
│   │       └── info.py              # Описание сервиса и готовность зависимостей
│   └── rag/                         # Пайплайн обработки и поиска
│       ├── config.py                # Настройки моделей и пайплайна из YAML/окружения
│       ├── types.py                 # Типы чанков, результатов поиска и источников
│       ├── errors.py                # Ошибки недоступности внешних зависимостей
│       ├── clients.py               # Клиенты embedding, BM25, reranker и LLM
│       ├── parsing.py               # Docling, OCR, описание картинок и кэш разбора
│       ├── chunking.py              # Структурные чанки с заголовками и страницами
│       ├── indexing.py              # Файл → чанки → векторы → индекс Qdrant
│       ├── retrieval.py             # Хранилище Qdrant, hybrid-поиск и reranking
│       └── answer.py                # Контекст, промпт и ответ LLM с источниками
├── ui/
│   └── app.py                       # Streamlit: вход, регистрация, документы и вопросы
├── migrations/
│   ├── env.py                       # Подключение Alembic к БД и метаданным ORM
│   └── versions/                    # Последовательные миграции схемы PostgreSQL
├── data/
│   ├── documents/                   # Исходный корпус для make seed
│   ├── uploads/                     # Загруженные файлы; создаётся при запуске
│   └── parsed/                      # Кэш Docling; создаётся при обработке
├── scripts/
│   └── entrypoint-api.sh            # Миграции БД и запуск Uvicorn в контейнере
├── tests/
│   ├── conftest.py                  # Тестовая БД, Qdrant и подмена серверов моделей
│   ├── test_api.py                  # API, JWT, поиск, история и статистика
│   ├── test_worker.py               # Обработка очереди и восстановление после сбоев
│   ├── test_parsing.py              # Разбор Docling и кэширование
│   ├── test_migrations.py           # Миграции и сохранение данных сервиса
│   └── test_ui.py                   # Формы Streamlit, регистрация и показ источников
├── config.yaml                      # Модели, адреса, chunking и параметры поиска
├── .env.example                     # Шаблон переменных окружения
├── .env                             # Локальные секреты; исключён из Git
├── Dockerfile                       # Образ приложения с непривилегированным USER
├── docker-compose.yml               # API, worker, UI, базы и серверы моделей
├── .dockerignore                    # Исключения из контекста Docker-сборки
├── Makefile                         # Запуск, остановка, логи, seed и проверки
├── alembic.ini                      # Конфигурация миграций
├── pyproject.toml                    # Зависимости и настройки инструментов разработки
├── uv.lock                          # Закреплённые версии зависимостей
└── README.md                        # Устройство сервиса и инструкции запуска
```

Каталоги `uploads` и `parsed` содержат рабочие данные и исключены из Git.
Базы PostgreSQL и Qdrant, а также скачанные модели находятся в именованных Docker volumes,
а не в каталогах репозитория.

## Миграции и проверки

Схема PostgreSQL управляется Alembic. При старте API выполняется `alembic upgrade head`;
миграции расположены в `migrations/versions/`. Текущая схема содержит таблицы `users`,
`documents` и `queries`.

Локальные проверки без скачивания моделей:

```bash
uv sync --locked
make check
```

Для запуска API вне Docker каталоги `data/uploads` и `data/parsed` должны быть доступны
на запись текущему пользователю (после Docker при необходимости верните их владельца).
Поднимите зависимости через Compose, заполните `.env`, затем:

```bash
docker compose up -d postgres qdrant embed rerank vision
uv run alembic upgrade head
uv run uvicorn app.main:create_app --factory --port 8080
# В отдельных терминалах:
uv run python -m app.worker
uv run streamlit run ui/app.py
```
