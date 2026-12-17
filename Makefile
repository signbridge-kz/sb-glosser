# sb-glosser — команды для запуска. `make help` — список.

# Репозиторий с релизом весов; по умолчанию gh берёт его из git remote.
REPO       ?=
MODEL_TAG  ?= model-v1
MODEL_FILE := sb-glosser-model.tar.gz

.PHONY: help setup model train dev run build test lint fmt docker

help:
	@echo "make setup   поставить зависимости (Python через uv, фронт через npm)"
	@echo "make model   скачать готовые веса модели в data/model (нужен gh)"
	@echo "make train   обучить модель на data/dataset.jsonl (CPU, ~20 мин)"
	@echo "make dev     бэкенд :8000 + фронт :3000 с перезагрузкой при правках"
	@echo "make run     собрать фронт и запустить всё на одном порту :8000"
	@echo "make test    линтер и тесты"
	@echo "make docker  то же, что make run, но в Docker"

setup:
	uv sync
	cd frontend && npm ci

model:
	@command -v gh >/dev/null || { echo "Нужен GitHub CLI (gh): https://cli.github.com"; exit 1; }
	mkdir -p data
	gh release download $(MODEL_TAG) $(if $(REPO),-R $(REPO)) -p $(MODEL_FILE) -D data --clobber
	rm -rf data/model && tar -xzf data/$(MODEL_FILE) -C data && rm data/$(MODEL_FILE)
	@echo "Веса в data/model"

train:
	uv run sb-glosser train

dev:
	@trap 'kill 0' INT TERM EXIT; \
	uv run sb-glosser serve --reload & \
	(cd frontend && npm run dev) & \
	wait

build:
	cd frontend && npm run build

run: build
	uv run sb-glosser serve

test: lint
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

docker:
	mkdir -p data
	docker compose up --build
