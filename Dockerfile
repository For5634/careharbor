FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY skills ./skills
COPY run_studio.py ./run_studio.py
COPY models/careharbor-qwen2.5-7b-ft/Modelfile ./models/careharbor-qwen2.5-7b-ft/Modelfile

EXPOSE 8080 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD sh -c 'TARGET_PORT="${PORT:-$( [ "${STUDIO_MODE:-false}" = "true" ] && echo 7860 || echo 8080 )}"; curl -fsS "http://127.0.0.1:${TARGET_PORT}/config" >/dev/null || exit 1'

CMD ["sh", "-c", "if [ \"${STUDIO_MODE:-false}\" = \"true\" ]; then exec python run_studio.py; else exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}; fi"]
