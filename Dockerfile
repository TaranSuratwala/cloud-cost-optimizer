FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/app/data \
    EXPORT_DIR=/app/data/exports

WORKDIR /app

RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY cost_optimizer.py pyproject.toml ./
COPY src ./src
COPY prompts ./prompts

RUN mkdir -p /app/data/exports && chown -R appuser:appgroup /app

USER appuser

ENTRYPOINT ["python", "cost_optimizer.py"]
