# Ep 16: our FastAPI app (Ep 14) in a container. Build context: the repo root (see docker-compose.yml).
# It runs with LLM_ENGINE=vllm (the model is in the vllm container) or LLM_ENGINE=fake (no GPU).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000

WORKDIR /srv

# 1. the packages first: this layer is reused until requirements-api.txt changes, so code edits rebuild in seconds
COPY chat-app/docker/requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# 2. only the files the API needs: the app, the start script, and the project settings (system prompt, sampling)
COPY projects/dotnet-office-ai/config.py projects/dotnet-office-ai/config.py
COPY chat-app/backend/app chat-app/backend/app
COPY chat-app/backend/run_server.py chat-app/backend/run_server.py

# 3. never run as root inside the container
RUN useradd --create-home --uid 10001 api
USER api

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["python", "chat-app/backend/run_server.py"]
