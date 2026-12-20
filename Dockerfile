FROM node:22-bookworm-slim AS frontend
WORKDIR /build/frontend
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12.10-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/backend TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY backend/requirements.cpu.txt /tmp/requirements.cpu.txt
RUN --mount=type=cache,target=/root/.cache/pip unset PIP_NO_CACHE_DIR && python -m pip install --upgrade pip && \
    python -m pip install -r /tmp/requirements.cpu.txt
COPY backend/requirements.txt /tmp/requirements.txt
COPY backend/requirements.lock.txt /tmp/requirements.lock.txt
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN --mount=type=cache,target=/root/.cache/pip unset PIP_NO_CACHE_DIR && python -m pip install -r /tmp/requirements.lock.txt && \
    python -m pip check && python -m pip freeze > /opt/requirements.resolved.txt && \
    python -c "import torch; assert torch.version.cuda is None; from FlagEmbedding import BGEM3FlagModel; import ragas, langchain_openai, langchain_ollama; print('CPU/model/RAG dependencies import successfully')"
COPY backend/ ./backend/
COPY config.ini ./
COPY samples/ ./samples/
COPY scripts/ ./scripts/
COPY --from=frontend /build/frontend/dist ./frontend/dist
EXPOSE 8765
CMD ["python", "-m", "uvicorn", "actfrist.main:app", "--host", "0.0.0.0", "--port", "8765"]
