# Stage 1: Build React + Vite studio & public showcase bundle (`web/dist`)
FROM node:22-slim AS web-builder

WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# Stage 2: Production Python 3.12 FastAPI + Unified SPA Runtime
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

# Create an unprivileged runtime account (`synqra`, UID/GID 10001) before copying source files.
RUN groupadd --gid 10001 synqra \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin synqra

WORKDIR /app

COPY --chown=synqra:synqra pyproject.toml README.md alembic.ini ./
COPY --chown=synqra:synqra app ./app
COPY --from=web-builder --chown=synqra:synqra /web/dist ./web/dist

RUN pip install --no-cache-dir . \
    && mkdir -p /app/data \
    && chown -R synqra:synqra /app

USER synqra

EXPOSE 8080

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
