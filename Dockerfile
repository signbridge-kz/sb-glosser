# Один образ: собранный фронт отдаёт сам бэкенд, всё на порту 8000.

FROM node:22-alpine AS frontend
WORKDIR /src
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    SB_DATA_DIR=/app/data \
    HF_HOME=/app/data/hf-cache
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY sb_glosser/ sb_glosser/
COPY seed/ seed/
RUN uv sync --frozen --no-dev
COPY --from=frontend /src/out frontend/out
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["sb-glosser", "serve", "--host", "0.0.0.0", "--port", "8000"]
