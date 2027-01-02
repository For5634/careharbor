FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}"

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 1000 careharbor \
    && useradd -M -u 1000 -g 1000 --home-dir /app --shell /usr/sbin/nologin careharbor

COPY --from=builder /opt/venv /opt/venv
COPY --chown=careharbor:careharbor app ./app
COPY --chown=careharbor:careharbor alembic.ini ./alembic.ini
COPY --chown=careharbor:careharbor alembic ./alembic
COPY --chown=careharbor:careharbor skills ./skills
COPY --chown=careharbor:careharbor run_studio.py ./run_studio.py
COPY --chown=careharbor:careharbor models/careharbor-qwen2.5-7b-ft/Modelfile ./models/careharbor-qwen2.5-7b-ft/Modelfile

RUN mkdir -p /app/data && chown -R careharbor:careharbor /app/data

USER careharbor

EXPOSE 8080 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD sh -c 'IS_STUDIO=false; if [ "${STUDIO_MODE:-false}" = "true" ] || [ -n "${SPACE_ID:-}" ] || [ -n "${MODELSCOPE_ENVIRONMENT:-}" ]; then IS_STUDIO=true; fi; TARGET_PORT="${PORT:-$( [ "$IS_STUDIO" = "true" ] && echo 7860 || echo 8080 )}"; curl -fsS "http://127.0.0.1:${TARGET_PORT}/config" >/dev/null || exit 1'

CMD ["sh", "-c", "if [ \"${STUDIO_MODE:-false}\" = \"true\" ] || [ -n \"${SPACE_ID:-}\" ] || [ -n \"${MODELSCOPE_ENVIRONMENT:-}\" ]; then exec python run_studio.py; else exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}; fi"]
