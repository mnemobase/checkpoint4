# RAG-сервис: вопрос-ответ по загруженным документам

Сервис отвечает на вопросы по загруженным документам (PDF, DOCX, PPTX, HTML, MD, TXT) только по
найденным фрагментам, со ссылками `[n]` на файл и страницы. Если ответа нет — фраза «В документах
нет ответа на этот вопрос.».

- **Разбор:** Docling в фоновом worker'е; рисунки описывает VLM (Xiaomi-OCR), описание индексируется
  как текст.
- **Поиск:** `bm25`, `dense` (Qwen3-Embedding-0.6B), `hybrid` (RRF в Qdrant), `hybrid_rerank`
  (+ Qwen3-Reranker-0.6B).
- **Стек:** FastAPI (JWT), Streamlit, PostgreSQL, Qdrant, модели на llama.cpp (CPU), внешний LLM по
  OpenAI-совместимому API.

Ноутбуки: ЧП2 — [`EDA.ipynb`](notebooks/EDA.ipynb) и [`practical_value.pdf`](docs/practical_value.pdf);
ЧП3 — [`ML.ipynb`](notebooks/ML.ipynb). Полный запуск — [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

## Архитектура

```mermaid
flowchart LR
    user(["Пользователь / curl"]) --> api
    user --> ui["ui — Streamlit :8501"]
    ui -->|"HTTP + JWT"| api["api — FastAPI :8080"]
    api --> pg[("postgres: пользователи, документы-очередь, история, эксперименты")]
    api --> qd[("qdrant: dense + sparse векторы чанков")]
    api --> embed["embed — Qwen3-Embedding-0.6B (llama.cpp)"]
    api --> rerank["rerank — Qwen3-Reranker-0.6B (llama.cpp)"]
    api --> llm[["внешний LLM (OpenAI-совместимый API)"]]
    api -.->|"/health"| vision
    worker["worker — Docling → чанки → индекс"] -->|"забирает pending"| pg
    worker --> qd
    worker --> embed
    worker --> vision["vision — Xiaomi-OCR VLM (llama.cpp)"]
```

- `api` ставит загруженный документ в очередь (`documents`, статус `pending`); `worker` разбирает его,
  режет на чанки и пишет в Qdrant. Ошибка разбора — статус `failed`, worker берёт следующий.
- `/forward`: поиск → LLM с пронумерованными фрагментами → ответ с источниками и запись в историю.
  `/retrieve` — только поиск.
- Эксперименты и ноутбуки используют тот же `src/rag` на отдельных коллекциях (`exp_chunks_*`);
  результаты в `runs/<имя>/` API импортирует при старте (`/experiments`, `/models/compare`).

## Запуск

Нужны Docker (≥ 6 CPU и ~12 ГБ памяти для VM) и ключ LLM. Модели скачиваются при первом старте.

```bash
cp .env.example .env              # LLM_API_KEY, JWT_SECRET, POSTGRES_PASSWORD, QDRANT_API_KEY, ADMIN_*
docker compose up -d --build
until curl -sf localhost:8080/health >/dev/null; do sleep 15; done
docker compose exec api python -m app.cli seed    # корпус data/documents в очередь worker'а
```

API и Swagger — <http://localhost:8080/docs>, интерфейс — <http://localhost:8501>.

## Результаты

4 статьи (2 целевые, 2 помехи), 30 вопросов, `exp_chunks_512`, k = 10, бутстрэп по вопросам.
Подробно — в [`ML.ipynb`](notebooks/ML.ipynb).

| Режим | MRR@10 | Hit@5 | Задержка | Ragas factual correctness |
|---|---|---|---|---|
| `bm25` | 0.750 ± 0.070 | 0.885 | 6 мс | 0.589 |
| `dense` | 0.831 ± 0.056 | 1.000 | 93 мс | 0.615 |
| `hybrid` | 0.813 ± 0.061 | 0.962 | 98 мс | **0.667** |
| `hybrid_rerank` | **0.923 ± 0.034** | **1.000** | 7.3 с | 0.565 |

## Структура репозитория

```
├── config.yaml  .env.example  pyproject.toml  uv.lock
├── Dockerfile  docker-compose.yml     # api, worker, ui, postgres, qdrant, embed, rerank, vision
├── alembic.ini  migrations/           # схема PostgreSQL
├── data/documents/                    # корпус (4 PDF)
├── eval/questions.jsonl               # 30 вопросов с эталонными страницами
├── runs/                              # результаты экспериментов
├── notebooks/                         # EDA.ipynb, ML.ipynb, figures/
│   └── utils/                         # eda.py, ml.py, plots.py — функции ноутбуков
├── docs/                              # practical_value, RUNBOOK
├── scripts/                           # entrypoint-api.sh, run_experiments.sh, build_pdf.py
├── src/rag/                           # ядро: cli, config, types, components (сборка)
│   ├── ingestion/                     # разбор Docling, чанкинг, индексация
│   ├── search/                        # модели поиска, Qdrant, режимы, аугментации запроса
│   ├── llm/                           # клиент LLM, промпт и ответ со ссылками
│   └── evaluation/                    # метрики поиска, эксперименты, Ragas
├── src/app/                           # FastAPI: api/, schemas/, services/, db/, core/
├── src/worker/                        # очередь documents → разбор → индекс
├── ui/                                # Streamlit, ходит только в API; tabs/ — вкладки
└── tests/                             # pytest с фейковыми клиентами моделей
```

## Тесты

```bash
uv run pytest            # -m slow — с настоящим Docling и токенизатором
uv run ruff check . && uv run mypy src ui
```
