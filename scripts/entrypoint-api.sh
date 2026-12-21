#!/bin/sh
# Запуск API в контейнере: сначала миграции БД, затем uvicorn (фабрика приложения).
set -e
alembic upgrade head
exec uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8080
