# Minimal, non-root image for the Verified Fun Facts API.
# Render deploys from render.yaml (native Python runtime); this Dockerfile lets reviewers run
# the same app locally with one command and keeps the image free of secrets.
#
#   docker build -t adiiva .
#   docker run --rm -p 8000:8000 --env-file .env adiiva      (or -e VAR=... for each secret)
#
# --env-file is optional: with no TURSO_* the app falls back to local SQLite seeded from samples/.
# See "Run in Docker" in README.md.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src ./src
COPY samples ./samples

# Run as an unprivileged user; only data/ and .cache/ are writable (local SQLite fallback + caches)
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data /app/.cache \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8000')+'/healthz', timeout=4)"

CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT} --workers 1"]
