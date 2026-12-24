.PHONY: up down logs seed check

up:
	mkdir -p data/uploads data/parsed
	docker compose run --rm --no-deps --build --user 0 --entrypoint sh api \
		-c 'chown -R 10001:10001 /app/data/uploads /app/data/parsed'
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f --tail=100

seed:
	docker compose exec api python -m app.cli seed

check:
	uv run --locked ruff check .
	uv run --locked mypy src ui
	uv run --locked pytest
