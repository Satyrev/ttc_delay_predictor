FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN useradd --create-home --uid 1000 app
WORKDIR /app

# Dependency layer: only rebuilt when pyproject, README or the code change.
COPY pyproject.toml README.md ./
COPY docker/constraints.txt docker/constraints.txt
COPY src/ src/
RUN pip install --no-cache-dir ".[serve]" -c docker/constraints.txt

# Serving snapshot (model + history) is copied last.
COPY serving/ serving/

ENV TTC_SERVING_DIR=/app/serving
USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os,sys,urllib.request; p=os.environ.get('PORT','8000'); sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{p}/health', timeout=3).status==200 else 1)"

# Shell form so ${PORT} expands (Render injects it); exec keeps uvicorn as PID 1 for signals.
CMD exec uvicorn --factory ttcdelay.api:app_from_env --host 0.0.0.0 --port ${PORT:-8000}
